#!/usr/bin/env python3
"""Replay and time the RSA loss on existing maps. No model/planner is imported."""
import argparse
import json
import os
from pathlib import Path
import platform
import statistics
import sys
import time

import numpy as np
import scipy

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from attack_toolkit.src.search.rsa_connectivity import arrays_from_vectors
from attack_toolkit.src.search.rsa_connectivity_inputs import file_sha256, prepare_reference


def read(path):
    return json.loads(Path(path).read_text())


def distribution(values):
    return dict(mean_ms=1000*statistics.mean(values),
                median_ms=1000*statistics.median(values),
                p95_ms=1000*float(np.percentile(values, 95)))


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--reference-root', type=Path, required=True)
    parser.add_argument('--goal-dir', type=Path, default=Path('dataset/goal_states_asymmetric_lanelet2'))
    parser.add_argument('--expected-diagnostic', type=Path,
                        help='Previously recorded continuous-loss results.json; read only')
    parser.add_argument('--timing-frames', type=int, default=20)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Choose a new report path; existing evidence will not be overwritten')
    if not 1 <= args.timing_frames <= 100 or not 1 <= args.repeats <= 30:
        raise ValueError('Timing is bounded to 100 frames and 30 repeats')
    root = args.reference_root
    tokens = read(root/'search_manifest.json')['tokens']
    start = time.perf_counter()
    contexts, spec = prepare_reference(root, tokens, args.goal_dir)
    preflight_seconds = time.perf_counter()-start
    expected = {}
    if args.expected_diagnostic:
        expected = {(r['token'], r['q']): r
                    for r in read(args.expected_diagnostic)['0.5']['records']}
        if set(expected) != {(t, q) for t in tokens for q in (100, 200, 400)}:
            raise ValueError('Expected diagnostic is not the same complete checkpoint panel')
    maps, hashes = {}, {}
    for q in ('clean', 100, 200, 400):
        path = (root/'results/map/clean/pts_bbox/nuscmap_results.json' if q == 'clean'
                else root/('q%d/results/map/attack/pts_bbox/nuscmap_results.json'%q))
        rows = read(path)['results']
        if [row['sample_token'] for row in rows] != tokens:
            raise ValueError('Cached map token order differs: '+str(path))
        maps[q] = {row['sample_token']: arrays_from_vectors(row['vectors']) for row in rows}
        hashes[str(q)] = file_sha256(path)
    max_loss_error = max_capacity_error = 0.
    key_case, replay_rows = [], []
    for token in tokens:
        contexts[token].score(maps['clean'][token], verify_clean=True)
        for q in (100, 200, 400):
            value = contexts[token].score(maps[q][token])
            if expected:
                old = expected[token, q]
                if value['eligible_goal_ids'] != old['eligible_goals']:
                    raise AssertionError('Frozen goal set changed: '+token)
                max_loss_error = max(max_loss_error, abs(value['loss']-old['latest_loss']))
                max_capacity_error = max(max_capacity_error,
                    float(np.max(np.abs(np.array(value['goal_clearances'])-old['capacities']))))
                if max_loss_error > 1e-10 or max_capacity_error > 1e-10:
                    raise AssertionError('Connectivity replay differs from frozen diagnostic')
            row = dict(token=token, q=q, loss=value['loss'],
                       eligible_goal_ids=value['eligible_goal_ids'],
                       selected_goal=value['selected_goal'])
            replay_rows.append(row)
            if token == '750123005f1d4566a68270072997382b':
                key_case.append(row)
    selected = tokens[:args.timing_frames]
    times = {name: [] for name in ('preprocessing_seconds', 'clearance_seconds',
                                   'graph_seconds', 'loss_seconds')}
    for _ in range(args.repeats):
        for token in selected:
            for q in (100, 200, 400):
                value = contexts[token].score(maps[q][token])
                for name in times:
                    times[name].append(value[name])
    historical_seconds = []
    for token in tokens:
        trace = root/'search'/token/'queries.jsonl'
        if trace.exists():
            historical_seconds.extend(read_line['seconds'] for read_line in
                                      (json.loads(line) for line in trace.read_text().splitlines()))
    mean_seconds = statistics.mean(times['loss_seconds'])
    report = dict(
        type='cached_loss_readiness_check', new_model_calls=0, new_HybridAStar_runs=0,
        reference=spec, cached_map_sha256=hashes,
        expected_diagnostic_sha256=(file_sha256(args.expected_diagnostic)
                                    if args.expected_diagnostic else None),
        environment=dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                         platform=platform.platform(), cpu_count=os.cpu_count()),
        preflight=dict(frames=len(contexts), eligible_goals=sum(len(c.eligible) for c in contexts.values()),
                       excluded_actual=sum(c.excluded_actual for c in contexts.values()),
                       excluded_proxy=sum(c.excluded_proxy for c in contexts.values()),
                       seconds=preflight_seconds),
        replay=dict(clean_maps=len(tokens), attack_maps=len(replay_rows),
                    expected_comparison='PASS' if expected else 'NOT REQUESTED',
                    maximum_loss_error=max_loss_error if expected else None,
                    maximum_capacity_error=max_capacity_error if expected else None,
                    key_case=key_case),
        timing=dict(tokens=selected, unique_attack_maps=3*len(selected), repeats=args.repeats,
                    measurements=len(times['loss_seconds']), components={k: distribution(v) for k, v in times.items()},
                    estimated_added_seconds_per_400_queries=400*mean_seconds,
                    estimated_added_serial_hours_per_40000_queries=40000*mean_seconds/3600),
        historical_query_timing=dict(records=len(historical_seconds),
            mean_seconds=statistics.mean(historical_seconds) if historical_seconds else None,
            note='Old logged render + forward + loss + write-ahead time; excludes BO proposal and most state saving'),
        limits=['Cached maps only; no end-to-end model/BO/planning timing or attack success measurement.',
                'Estimated overhead adds this whole loss time and conservatively does not subtract old Chamfer time.',
                'Raw per-frame preflight and input hashes preserve the frozen eligibility contract.'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps({key: report[key] for key in ('preflight', 'replay', 'timing', 'historical_query_timing')}, indent=2))


if __name__ == '__main__':
    main()
