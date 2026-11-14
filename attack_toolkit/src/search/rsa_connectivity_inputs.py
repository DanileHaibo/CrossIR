"""Read and verify existing clean caches; never invoke planning or inference."""
import hashlib
import json
from pathlib import Path

import numpy as np

from .rsa_connectivity import (
    PROTOCOL, VERSION, ClearanceGrid, ConnectivityObjective, arrays_from_vectors)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def guard_output(root):
    """Reject old/lost manifests before touching their historical artifacts."""
    root = Path(root)
    manifest = root/'search_manifest.json'
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if saved.get('connectivity', {}).get('protocol', {}).get('version') != VERSION:
            raise ValueError('Output contains another RSA loss; use a new output tag')
    elif any((root/'search').glob('*/state.pt')):
        raise ValueError('Existing search states have no loss manifest; use a new output tag')


def prepare_reference(reference_root, tokens, goal_dir, expected_fingerprints=None):
    """Require the audited clean map, trajectories and their exact goal files.

    Only clean data is consulted. Attack trajectories and old query selections
    cannot influence eligibility or any score. The returned contexts share one
    fixed graph and can be reused throughout the new 400-call runs.
    """
    reference_root, goal_dir = Path(reference_root), Path(goal_dir)
    run_path = reference_root/'search_manifest.json'
    run = json.loads(run_path.read_text())
    plan_dir = reference_root/'q100/results/planning'
    cache_path = plan_dir/'validated_cache_manifest.json'
    cache = json.loads(cache_path.read_text())
    clean_path = reference_root/'results/map/clean/pts_bbox/nuscmap_results.json'
    if len(tokens) != len(set(tokens)) or not tokens:
        raise ValueError('Invalid requested token panel')
    if run.get('tokens') != tokens or cache.get('tokens') != tokens:
        raise ValueError('Clean reference token order/panel differs')
    if cache.get('schema') != 1 or cache.get('clean') != file_sha256(clean_path):
        raise ValueError('Unverified or changed clean prediction cache')
    for key, value in (expected_fingerprints or {}).items():
        if run.get(key) != value:
            raise ValueError('Clean reference model/data fingerprint differs: '+key)
    repo = Path(__file__).resolve().parents[3]
    vehicle_config = 'attack_toolkit/configs/HybridAStar.yaml'
    if cache.get('planner', {}).get(vehicle_config) != file_sha256(repo/vehicle_config):
        raise ValueError('Vehicle/goal configuration differs from cached clean planning')
    records = json.loads(clean_path.read_text())['results']
    if [row['sample_token'] for row in records] != tokens:
        raise ValueError('Clean map token order/panel differs')
    grid = ClearanceGrid()
    contexts, reports, errors = {}, {}, {}
    for row in records:
        token = row['sample_token']
        try:
            goal_path = goal_dir/(token+'.json')
            trajectory_path = plan_dir/'clean'/(token+'.json')
            if cache['goals'].get(token) != file_sha256(goal_path):
                raise ValueError('Goals differ from cached clean planning')
            if cache['trajectories']['clean'].get(token) != file_sha256(trajectory_path):
                raise ValueError('Clean trajectory cache changed')
            goals = json.loads(goal_path.read_text())
            trajectories = json.loads(trajectory_path.read_text())
            if len(trajectories) != len(goals):
                raise ValueError('Goal/trajectory counts differ')
            for trajectory in trajectories:
                a = np.asarray(trajectory, dtype=float)
                if len(a) and (a.ndim != 2 or a.shape[1] < 2 or not np.isfinite(a).all()):
                    raise ValueError('Malformed cached clean trajectory')
            context = ConnectivityObjective(grid, goals, [bool(t) for t in trajectories],
                                            arrays_from_vectors(row['vectors']))
            contexts[token] = context
            reports[token] = dict(eligible_goal_ids=context.eligible,
                                  excluded_actual=context.excluded_actual,
                                  excluded_proxy=context.excluded_proxy,
                                  clean_capacities=[None if np.isinf(c) else c
                                                    for c in context.clean_capacities])
        except (ValueError, KeyError, OSError) as error:
            errors[token] = str(error)
    if errors:
        raise ValueError('Connectivity preflight failed; no samples may be dropped: '+
                         json.dumps(errors, sort_keys=True))
    spec = dict(protocol=PROTOCOL, reference_manifest_sha256=file_sha256(run_path),
                clean_cache_manifest_sha256=file_sha256(cache_path),
                clean_map_sha256=file_sha256(clean_path),
                implementation_sha256=file_sha256(Path(__file__).with_name('rsa_connectivity.py')),
                inputs_implementation_sha256=file_sha256(__file__),
                reference_model={key: run[key] for key in
                                 ('checkpoint_sha256', 'infos_sha256', 'annotations_sha256')},
                frozen_goals=reports)
    return contexts, spec
