#!/usr/bin/env python3
"""Evaluate cached RSA maps on the predefined genuine-boundary diagnostic subset.

The headline panel remains all 100 frames. This performs no model inference.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def read(path):
    return json.loads(Path(path).read_text())


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--output', type=Path, default=Path('outputs/shared_gp_real_boundary_subset'))
    args = parser.parse_args()
    import torch
    from mmcv import Config
    from mmdet3d.datasets import build_dataset
    import projects.mmdet3d_plugin
    exp = Path('dataset/maptr-bevpool/train_invisible_dual_rsa_asymmetric_shared_gp_k3_q400')
    manifest = read(exp/'search_manifest.json')
    modes = read(exp/'domain_preflight.json')['domain_modes']
    tokens = [t for t in manifest['tokens'] if modes[t] == 'two_real_boundaries']
    excluded = [t for t in manifest['tokens'] if t not in tokens]
    assert len(tokens) == 96 and len(excluded) == 4
    assert all((exp/'search'/t/'q400/summary.json').is_file() for t in manifest['tokens'])
    cfg = Config.fromfile('projects/configs/maptr/maptr_tiny_r50_24e_bevpool_asymmetric.py')
    cfg.data.test.test_mode = True
    dataset = build_dataset(cfg.data.test)
    info = {i['token']: i for i in dataset.data_infos}
    dataset.data_infos = [info[t] for t in tokens]
    args.output.mkdir(parents=True, exist_ok=True)
    result = dict(diagnostic_only=True, coverage=96, headline_panel=100,
                  excluded_by_preflight=excluded, tokens=tokens, base_code=manifest['code'], checkpoints=[])
    clean = []
    frontier = {str(k): [] for k in (1, 2, 3)}
    for token in tokens:
        state = torch.load(str(exp/'search'/token/'state.pt'), map_location='cpu')
        assert state['calls'] == 400 and state['last_error'] is None
        clean.extend(state['clean'])
        for k in (1, 2, 3):
            frontier[str(k)].append(min(r['loss'] for r in state['optimizer']['records'] if r['k'] <= k))
    result['observed_loss_with_source_cap'] = {k: sum(v)/len(v) for k,v in frontier.items()}
    result['clean_map_metrics'] = dataset.evaluate(clean, metric=['chamfer'],
                                                   jsonfile_prefix=str(args.output/'clean'))
    for q in (100, 200, 400):
        predictions, bests = [], []
        for token in tokens:
            folder = exp/'search'/token/('q%d'%q)
            predictions.extend(torch.load(str(folder/'prediction.pt'), map_location='cpu'))
            bests.append(read(folder/'summary.json')['best'])
        metrics = dataset.evaluate(predictions, metric=['chamfer'],
                                   jsonfile_prefix=str(args.output/('q%d'%q)))
        result['checkpoints'].append(dict(queries=q, coverage=96, map_metrics=metrics,
            mean_loss=sum(b['loss'] for b in bests)/96,
            source_counts=dict(Counter(b['k'] for b in bests))))
    (args.output/'summary.json').write_text(json.dumps(result, indent=2))
    print('GENUINE_BOUNDARY_SUBSET_EXPORTED_WITHOUT_MODEL_INFERENCE')


if __name__ == '__main__':
    main()
