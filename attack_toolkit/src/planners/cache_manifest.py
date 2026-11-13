"""Validate complete trajectory caches against their exact offline inputs."""
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def signature(root, goal_dir, threshold):
    root, goal_dir = Path(root), Path(goal_dir)
    maps = root/'results/map'
    clean = json.loads((maps/'clean/pts_bbox/nuscmap_results.json').read_text())['results']
    attack = json.loads((maps/'attack/pts_bbox/nuscmap_results.json').read_text())['results']
    tokens = [r['sample_token'] for r in clean]
    assert len(tokens) == len(set(tokens)) and tokens
    assert tokens == [r['sample_token'] for r in attack]
    source = Path(__file__).resolve().parents[3]
    files = [source/'attack_toolkit/configs/HybridAStar.yaml',
             source/'attack_toolkit/src/utils/utils_plan.py',
             Path(__file__).resolve(),
             source/'attack_toolkit/src/planners/HybridAStar_planner.py']
    files += sorted((source/'attack_toolkit/src/planners/HybridAStar').glob('*.py'))
    return dict(schema=1, tokens=tokens, threshold=float(threshold),
                clean=sha(maps/'clean/pts_bbox/nuscmap_results.json'),
                attack=sha(maps/'attack/pts_bbox/nuscmap_results.json'),
                gt={t: sha(maps/'gt'/(t+'.json')) for t in tokens},
                goals={t: sha(goal_dir/(t+'.json')) for t in tokens},
                planner={str(p.relative_to(source)): sha(p) for p in files})


def manifest(root, goal_dir, threshold):
    value = signature(root, goal_dir, threshold)
    plan = Path(root)/'results/planning'
    value['trajectories'] = {kind: {t: sha(plan/kind/(t+'.json')) for t in value['tokens']}
                             for kind in ('gt', 'clean', 'attack')}
    return value


def publish(root, goal_dir, threshold):
    path = Path(root)/'results/planning/validated_cache_manifest.json'
    value = manifest(root, goal_dir, threshold)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def validate(root, goal_dir, threshold):
    path = Path(root)/'results/planning/validated_cache_manifest.json'
    saved = json.loads(path.read_text())
    if saved != manifest(root, goal_dir, threshold):
        raise RuntimeError('Trajectory cache inputs, planner or outputs changed: '+str(path))
    return saved
