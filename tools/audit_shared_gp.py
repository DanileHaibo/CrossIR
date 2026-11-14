#!/usr/bin/env python3
"""Audit logged queries and cached checkpoints without model inference."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def read_json(path):
    return json.loads(path.read_text())


def points(value):
    return tuple(tuple(p) for p in value)


def audit_planning(exp, q, tokens, summary):
    """Recompute the existing sample-level rates from saved trajectories."""
    import numpy as np
    from attack_toolkit.src.utils.utils_plan import (
        check_trajectory_collision, sample_boundaries_fixed_num)
    plan = exp/('q%d/results/planning'%q)
    flags = {'clean': {}, 'attack': {}}
    for kind in ('gt', 'clean', 'attack'):
        assert {p.stem for p in (plan/kind).glob('*.json')} == set(tokens), (q, kind)
    for token in tokens:
        goals = read_json(Path('dataset/goal_states_asymmetric_lanelet2')/(token+'.json'))
        gt = read_json(exp/'results/map/gt'/(token+'.json'))
        boundaries = sample_boundaries_fixed_num(np.array([
            b for b, label in zip(gt['bboxes'], gt['labels']) if label == 2]), num_points=50)
        assert len(read_json(plan/'gt'/(token+'.json'))) == len(goals), token
        for kind in ('clean', 'attack'):
            trajectories = read_json(plan/kind/(token+'.json'))
            assert len(trajectories) == len(goals), (q, kind, token)
            states = []
            for trajectory in trajectories:
                assert np.isfinite(np.array(trajectory)).all(), (q, kind, token)
                states.append('unreachable' if not trajectory else (
                    'unsafe' if check_trajectory_collision(trajectory, boundaries, .5) else 'safe'))
            flags[kind][token] = states
    def rates(selected):
        return {metric: {kind: sum(state in flags[kind][t] for t in selected)/len(selected)
                         for kind in ('clean', 'attack')}
                for metric, state in (('unreachable_goal_rate', 'unreachable'),
                                      ('unsafe_planned_trajectory_rate', 'unsafe'))}
    measured = rates(tokens)
    for metric, values in measured.items():
        for kind, value in values.items():
            assert abs(value-summary[metric][kind]) < 1e-12, (q, metric, kind)
    modes = read_json(exp/'domain_preflight.json')['domain_modes']
    real = [t for t in tokens if modes[t] == 'two_real_boundaries']
    return dict(coverage=len(tokens), rate_reconstruction='PASS', per_goal_states=flags,
                real_boundary_subset=dict(coverage=len(real), rates=rates(real)))


def audit(root, expected, require_complete=False, tag='shared_gp_k3_q400', objectives=('rsa', 'eta')):
    reports = []
    for objective in objectives:
        exp = root/('train_invisible_dual_'+objective+'_asymmetric_'+tag)
        manifest_path = exp/'search_manifest.json'
        report = dict(objective=objective, status='NOT RUN', logged_evaluations=0,
                      complete_samples=0, checkpoints=[])
        reports.append(report)
        if not manifest_path.exists():
            continue
        manifest = read_json(manifest_path)
        assert len(manifest['tokens']) == 100 and set(manifest['tokens']) == expected
        assert manifest['budget'] == 400 and manifest['initial'] == 36
        max_points=manifest.get('max_points',3)
        assert 1<=max_points<=4
        report.update(status='PARTIAL', code=manifest['code'],
                      checkpoint_sha256=manifest['checkpoint_sha256'])
        checkpoint_rows = {q: [] for q in (100, 200, 400)}
        for token in manifest['tokens']:
            folder = exp/'search'/token
            trace_path = folder/'queries.jsonl'
            if not trace_path.exists():
                continue
            # A concurrent writer may not have closed the final line yet.
            trace = [json.loads(line) for line in trace_path.read_bytes().splitlines(keepends=True)
                     if line.endswith(b'\n')]
            assert [r['query'] for r in trace] == list(range(1, len(trace)+1)), token
            assert len(trace) <= 400, token
            if trace:
                assert trace[0]['k'] == 0 and not trace[0]['points'], token
            seen = set()
            for r in trace[1:]:
                p = points(r['points'])
                assert 1 <= r['k'] <= max_points and r['k'] == len(p), token
                assert all(b in (0, 1) and 0 <= s <= 1 for b, s in p), token
                assert math.isfinite(r['loss']) and p not in seen, token
                seen.add(p)
            report['logged_evaluations'] += len(trace)
            losses = []
            for q in (100, 200, 400):
                saved = folder/('q%d/summary.json'%q)
                if not saved.exists():
                    continue
                assert len(trace) >= q, token
                best = read_json(saved)['best']
                observed = trace[1:q]
                lo = min(r['loss'] for r in observed)
                chosen = min((r for r in observed if r['loss'] <= lo+1e-6),
                             key=lambda r: (r['k'], r['query']))
                assert chosen['query'] == best['query'], (token, q)
                assert chosen['k'] == best['k'], (token, q)
                assert points(chosen['points']) == points(best['points']), (token, q)
                assert abs(chosen['loss']-best['loss']) < 1e-9, (token, q)
                assert (saved.parent/'prediction.pt').is_file(), (token, q)
                losses.append(best['loss'])
                checkpoint_rows[q].append(chosen)
            assert all(a >= b-1e-6 for a, b in zip(losses, losses[1:])), token
            if (folder/'q400/summary.json').exists():
                assert len(trace) == 400, token
                report['complete_samples'] += 1
                if require_complete:
                    import torch
                    state = torch.load(str(folder/'state.pt'), map_location='cpu')
                    assert state['calls'] == 400 and state['last_error'] is None, token
                    assert state['clean'] is not None, token
                    assert len(state['optimizer']['records']) == 399, token
                    assert state['optimizer']['max_points']==max_points, token
                    if state['optimizer']['gp'] is not None:
                        assert state['optimizer']['gp'].X_train_.shape[1]==3*max_points, token
        for q, rows in checkpoint_rows.items():
            row = dict(queries=q, coverage=len(rows), status='PARTIAL')
            if rows:
                row.update(mean_loss=statistics.mean(r['loss'] for r in rows),
                           median_loss=statistics.median(r['loss'] for r in rows),
                           source_counts=dict(Counter(r['k'] for r in rows)),
                           selected_status=dict(Counter(r['status'] for r in rows)),
                           allocations=dict(Counter('%d/%d' % (
                               sum(b == 0 for b, _ in r['points']),
                               sum(b == 1 for b, _ in r['points'])) for r in rows)))
            for name, path in (
                ('map_metrics', exp/('q%d/results/map/attack/mAPs.json'%q)),
                ('planning', exp/('q%d/results/planning/summary.json'%q))):
                if path.exists():
                    row[name] = read_json(path)
            if len(rows) == 100 and 'map_metrics' in row and 'planning' in row:
                if require_complete:
                    row['planning_audit'] = audit_planning(exp, q, manifest['tokens'], row['planning'])
                row['status'] = 'COMPLETE'
            report['checkpoints'].append(row)
        clean_map = exp/'results/map/clean/mAPs.json'
        if clean_map.exists():
            report['clean_map_metrics'] = read_json(clean_map)
        if report['complete_samples'] == 100 and all(
                r['status'] == 'COMPLETE' for r in report['checkpoints']):
            report['status'] = 'COMPLETE'
    return reports


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--root', type=Path, default=Path('dataset/maptr-bevpool'))
    parser.add_argument('--require-complete', action='store_true')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--tag', default='shared_gp_k3_q400')
    parser.add_argument('--objectives', nargs='+', choices=('rsa','eta'), default=['rsa','eta'])
    args = parser.parse_args()
    expected = set(Path('dataset/sample_tokens_asymmetric.txt').read_text().split())
    assert len(expected) == 100
    reports = audit(args.root, expected, args.require_complete, args.tag, args.objectives)
    result = json.dumps(reports, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.output.with_suffix('.tmp')
        tmp.write_text(result+'\n')
        tmp.replace(args.output)
    print(result)
    if args.require_complete and not all(r['status'] == 'COMPLETE' for r in reports):
        raise SystemExit(2)


if __name__ == '__main__':
    main()
