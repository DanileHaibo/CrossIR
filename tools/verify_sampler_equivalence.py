#!/usr/bin/env python3
"""Compare the original and optimized next proposal at the paused real state."""
import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from attack_toolkit.src.search.shared_gp import SharedGP
from mmdetection3d.mmdet3d.apis.train_shared_gp_attack import scene_geometry


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--original-module', type=Path, required=True)
    args = parser.parse_args()
    ospec = importlib.util.spec_from_file_location('original_gp_equivalence', args.original_module)
    original = importlib.util.module_from_spec(ospec)
    ospec.loader.exec_module(original)
    pause = json.loads(Path('logs/rsa_sampler_pause.json').read_text())
    folder = Path('logs/rsa_sampler_pause')/pause['token']
    state = torch.load(str(folder/'state_before_fix.pt'), map_location='cpu')
    div, _, comp, _, _ = scene_geometry(pause['token'], 'rsa', rsa_fallback=True)
    domain = [div, comp]
    arcs = [np.r_[0., np.cumsum(np.linalg.norm(np.diff(e, axis=0), axis=1))] for e in domain]
    def feasible(p):
        xyz = [np.array([np.interp(s*arcs[b][-1], arcs[b], domain[b][:,0]),
                         np.interp(s*arcs[b][-1], arcs[b], domain[b][:,1]), -1.84]) for b,s in p]
        return all(np.linalg.norm(xyz[i][:2]-xyz[j][:2]) >= 3.
                   for i in range(len(xyz)) for j in range(i))
    old = original.SharedGP(feasible)
    diameters = [float(np.linalg.norm(np.ptp(e[:,:2],axis=0))) for e in domain]
    fast = SharedGP(feasible, boundary_lengths=[a[-1] for a in arcs], min_spacing=3.,
                    boundary_diameter_bounds=diameters)
    for opt in (old, fast):
        for key, value in copy.deepcopy(state['optimizer']).items():
            setattr(opt, key, value)
    start = time.perf_counter(); a = old.ask(initial=36); old_seconds = time.perf_counter()-start
    start = time.perf_counter(); b = fast.ask(initial=36); fast_seconds = time.perf_counter()-start
    assert a == b, (a, b)
    ra, rb = old.rng.get_state(), fast.rng.get_state()
    assert ra[0] == rb[0] and ra[2:] == rb[2:]
    np.testing.assert_array_equal(ra[1], rb[1])
    report = dict(status='PASS', token=pause['token'], calls=state['calls'],
                  next_proposal_sha256=hashlib.sha256(repr(a).encode()).hexdigest(),
                  identical_rng_state=True, old_seconds=old_seconds, fast_seconds=fast_seconds,
                  diameter_bounds=diameters, rejected_allocations=sorted(fast.impossible_allocations),
                  original_module_sha256=hashlib.sha256(args.original_module.read_bytes()).hexdigest(),
                  optimized_module_sha256=hashlib.sha256(Path('attack_toolkit/src/search/shared_gp.py').read_bytes()).hexdigest())
    Path('logs/sampler_actual_state_equivalence.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == '__main__':
    main()
