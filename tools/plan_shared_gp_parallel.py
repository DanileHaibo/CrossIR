#!/usr/bin/env python3
"""Run unchanged per-frame CPU planners while the two GPU searches continue.

All planner inputs come from completed search checkpoints. No model is built.
The existing serial launcher later aggregates validated trajectory caches.
"""
import argparse
import contextlib
import fcntl
import io
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from attack_toolkit.src.planners.cache_manifest import publish, sha, signature


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def copy_atomic(source, dest):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix('.tmp')
    shutil.copyfile(source, tmp)
    tmp.replace(dest)


def children(pid):
    path = Path('/proc/%d/task/%d/children' % (pid, pid))
    return [int(p) for p in path.read_text().split()] if path.exists() else []


def alive(pid):
    path = Path('/proc/%d/stat'%pid)
    return path.exists() and path.read_text().split()[2] != 'Z'


def stop_tree(pid):
    for child in children(pid):
        stop_tree(child)
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass


def bind_tree(pid, cpus):
    for task in Path('/proc/%d/task'%pid).glob('*'):
        try:
            os.sched_setaffinity(int(task.name), cpus)
        except ProcessLookupError:
            pass
    for child in children(pid):
        bind_tree(child, cpus)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--poll', type=float, default=5)
    args = parser.parse_args()
    assert 1 <= args.workers <= 8
    assert shutil.which('taskset'), 'taskset is required for independent planner CPU slots'
    allowed = sorted(os.sched_getaffinity(0))
    capacity = len(allowed)
    quota_file = Path('/sys/fs/cgroup/cpu.max')
    if quota_file.exists():
        quota, period = quota_file.read_text().split()
        if quota != 'max':
            capacity = min(capacity, int(quota)//int(period))
    assert capacity >= 2
    args.workers = min(args.workers, capacity//2)
    model_cpus = allowed[:capacity-args.workers]
    planner_cpus = allowed[capacity-args.workers:capacity]
    os.chdir(REPO)
    root = REPO/'logs/shared_gp_planning'
    root.mkdir(parents=True, exist_ok=True)
    lock = (root/'manager.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status_file = root/'status.json'
    if (root/'run.json').exists():
        raise RuntimeError('Prior planning run requires review: '+str(root))
    goals = REPO/'dataset/goal_states_asymmetric_lanelet2'
    env = dict(os.environ, PYTHONPATH=str(REPO), OMP_NUM_THREADS='4',
               OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    base = REPO/'dataset/maptr-bevpool'
    exps = {o: base/('train_invisible_dual_'+o+'_asymmetric_shared_gp_k3_q400')
            for o in ('rsa', 'eta')}
    manifests = {o: read(p/'search_manifest.json') for o, p in exps.items()}
    tokens = manifests['rsa']['tokens']
    assert len(tokens) == 100 and len(set(tokens)) == 100
    assert manifests['eta']['tokens'] == tokens
    assert len({m['code'] for m in manifests.values()}) == 1
    assert all(m['budget'] == 400 for m in manifests.values())
    controller = read(REPO/'logs/eta_parallel_status.json')
    assert controller['phase'] == 'RUNNING'
    controller_pid = controller['pid']
    launcher_pid = controller['launcher_paused']
    assert 'run_eta_parallel.py' in Path('/proc/%d/cmdline'%controller_pid).read_text()
    assert 'run_shared_gp_maptr.sh' in Path('/proc/%d/cmdline'%launcher_pid).read_text()
    model_pids = {}
    for o, parent in (('rsa', launcher_pid), ('eta', controller_pid)):
        found = [p for p in children(parent) if
                 'tools/attack.py' in Path('/proc/%d/cmdline'%p).read_text()]
        assert len(found) == 1, (o, found)
        model_pids[o] = found[0]

    def model_exported(o):
        exp = exps[o]
        paths = [exp/('q%d/results/map/attack/mAPs.json'%q) for q in (100, 200, 400)]
        paths += [exp/('results/map/%s/mAPs.json'%kind) for kind in ('clean', 'attack')]
        try:
            return all(isinstance(read(p), dict) for p in paths)
        except (OSError, ValueError):
            return False

    def check_models():
        for o, pid in model_pids.items():
            if not alive(pid) and not model_exported(o):
                raise RuntimeError(o+' model process exited without complete exports')

    # Stop parents only. Both independent model children continue normally.
    os.kill(controller_pid, signal.SIGSTOP)
    successful = False
    running = {}
    logs = {}
    completed = set()
    frames = {}
    try:
        metadata = dict(phase='STARTING', pid=os.getpid(), held_parents=[controller_pid, launcher_pid],
                        model_pids=model_pids, cpu_capacity=capacity, model_cpus=model_cpus,
                        planner_cpus=planner_cpus, orchestrator_sha256=sha(Path(__file__)),
                        model_source=manifests['rsa']['code'], started=time.time())
        write(root/'run.json', metadata)
        write(status_file, metadata)
        # Bound the AP worker pools too; they must not steal planner timeout slots.
        for pid in model_pids.values():
            bind_tree(pid, model_cpus)
        bind_tree(os.getpid(), model_cpus)
        import torch
        from mmcv import Config
        from mmdet3d.datasets import build_dataset
        import projects.mmdet3d_plugin  # Registers the existing dataset.
        cfg = Config.fromfile('projects/configs/maptr/maptr_tiny_r50_24e_bevpool_asymmetric.py')
        cfg.data.test.test_mode = True
        dataset = build_dataset(cfg.data.test)
        info = {i['token']: i for i in dataset.data_infos}
        assert set(info) == set(tokens)
        common = root/'common'

        def job_root(key):
            o, q, t = key
            return root/'jobs'/('%s_q%d'% (o, q))/t

        def ready(o, t):
            folder = exps[o]/'search'/t
            return ((folder/'q400/prediction.pt').is_file() and
                    (exps[o]/'results/map/gt'/(t+'.json')).is_file())

        def prepare(key):
            o, q, t = key
            dest = job_root(key)
            if dest.exists():
                raise RuntimeError('Prior job needs review, not automatic replay: '+str(dest))
            if (o, t) not in frames:
                state = torch.load(str(exps[o]/'search'/t/'state.pt'), map_location='cpu')
                assert state['calls'] == 400 and state['last_error'] is None, (o, t)
                frames[o, t] = state['clean']
            prediction_path = exps[o]/'search'/t/('q%d/prediction.pt'%q)
            prediction = torch.load(str(prediction_path), map_location='cpu')
            mp = dest/'results/map'
            mp.mkdir(parents=True)
            dataset.data_infos = [info[t]]
            with contextlib.redirect_stdout(io.StringIO()):
                dataset.format_results(frames[o, t], jsonfile_prefix=str(mp/'clean'))
                dataset.format_results(prediction, jsonfile_prefix=str(mp/'attack'))
            # Keep a source snapshot even if a later cached model invocation rewrites GT exports.
            copy_atomic(exps[o]/'results/map/gt'/(t+'.json'), mp/'gt'/(t+'.json'))
            used = {p.planner_cpu for p in running.values()}
            cpu = next(c for c in planner_cpus if c not in used)
            command = ['taskset', '-c', str(cpu), sys.executable, '-u',
                       'attack_toolkit/src/planners/HybridAStar_planner.py',
                       '--dataset', 'asymmetric', '--root_dir', str(dest),
                       '--goal_states_dir', str(goals), '--collision_threshold', '0.5',
                       '--attack-options', 'attack.type=invisible_dual', 'attack.loss='+o,
                       'attack.dataset=asymmetric', 'attack.tag=shared_gp_k3_q400']
            if key[:2] != ('rsa', 100):
                command += ['--gt_traj_dir', str(common/'gt'),
                            '--clean_traj_dir', str(common/'clean')]
            value = dict(model_source=manifests[o]['code'], checkpoint=sha(prediction_path),
                         orchestrator_sha256=sha(Path(__file__)),
                         inputs=signature(dest, goals, .5), command=command)
            write(dest/'inputs.json', value)
            out = (dest/'planner.log').open('w')
            logs[key] = out
            process = subprocess.Popen(command, cwd=REPO, env=env, stdout=out, stderr=subprocess.STDOUT)
            process.planner_cpu = cpu
            running[key] = process
            write(dest/'process.json', dict(pid=process.pid, started=time.time(), phase='RUNNING'))

        def finish(key, process):
            dest = job_root(key)
            logs.pop(key).close()
            if process.returncode:
                raise RuntimeError('Planner failed: '+str(dest))
            text = (dest/'planner.log').read_text()
            if 'Error during planning:' in text or 'Traceback (most recent call last):' in text:
                raise RuntimeError('Planner caught an exception: '+str(dest))
            assert (dest/'results/planning/summary.json').is_file()
            assert signature(dest, goals, .5) == read(dest/'inputs.json')['inputs']
            t = key[2]
            n = len(read(goals/(t+'.json')))
            for kind in ('gt', 'clean', 'attack'):
                saved = read(dest/'results/planning'/kind/(t+'.json'))
                assert len(saved) == n
                assert all(math.isfinite(x) for traj in saved for state in traj for x in state)
            if key[:2] == ('rsa', 100):
                for kind in ('gt', 'clean'):
                    copy_atomic(dest/'results/planning'/kind/(t+'.json'), common/kind/(t+'.json'))
                write(common/'ready'/(t+'.json'), dict(source=str(dest), inputs=read(dest/'inputs.json')))
            write(dest/'process.json', dict(phase='COMPLETE', finished=time.time(), returncode=0,
                                            timeouts=text.count('Planning timed out after')))
            completed.add(key)

        all_keys = [(o, q, t) for o in ('rsa', 'eta') for q in (100, 200, 400) for t in tokens]
        while len(completed) < 600:
            check_models()
            for key, process in list(running.items()):
                if process.poll() is not None:
                    del running[key]
                    finish(key, process)
            # First establish each frame's GT/clean cache once, then its other five cases.
            candidates = [('rsa', 100, t) for t in tokens]
            candidates += [k for k in all_keys if k[:2] != ('rsa', 100)]
            for key in candidates:
                if len(running) >= args.workers:
                    break
                if key in completed or key in running or not ready(key[0], key[2]):
                    continue
                if key[:2] != ('rsa', 100) and not (common/'ready'/(key[2]+'.json')).exists():
                    continue
                prepare(key)
            write(status_file, dict(phase='PLANNING', pid=os.getpid(), workers=args.workers,
                                   completed=len(completed), running=len(running), total=600,
                                   model_source=manifests['rsa']['code'],
                                   cpu_capacity=capacity, model_cpus=model_cpus, planner_cpus=planner_cpus,
                                   held_parents=[controller_pid, launcher_pid], updated=time.time()))
            if len(completed) < 600:
                time.sleep(args.poll)

        # Full map exports must exist before exact input equivalence is checked.
        while not all(model_exported(o) for o in exps):
            check_models()
            time.sleep(args.poll)
        for o, exp in exps.items():
            for q in (100, 200, 400):
                canonical = exp/('q%d'%q)
                clean = read(canonical/'results/map/clean/pts_bbox/nuscmap_results.json')
                attack = read(canonical/'results/map/attack/pts_bbox/nuscmap_results.json')
                by_token = {kind: {r['sample_token']: r for r in data['results']}
                            for kind, data in (('clean', clean), ('attack', attack))}
                for t in tokens:
                    job = job_root((o, q, t))
                    for kind in ('clean', 'attack'):
                        single = read(job/'results/map'/kind/'pts_bbox/nuscmap_results.json')['results']
                        assert single == [by_token[kind][t]], (o, q, t, kind)
                    for kind in ('gt', 'clean', 'attack'):
                        copy_atomic(job/'results/planning'/kind/(t+'.json'),
                                    canonical/'results/planning'/kind/(t+'.json'))
                publish(canonical, goals, .5)
        write(status_file, dict(phase='CACHES_READY', completed=600, total=600,
                               model_source=manifests['rsa']['code'], updated=time.time()))
        successful = True
    except BaseException as error:
        write(status_file, dict(phase='FAILED', error=str(error), completed=len(completed),
                               held_parents=[controller_pid, launcher_pid], updated=time.time()))
        raise
    finally:
        for process in running.values():
            # Only the CPU planner processes are children of this manager.
            if process.poll() is None:
                stop_tree(process.pid)
        for out in logs.values():
            out.close()
        # ETA's controller resumes the serial launcher after its model child exits.
        os.kill(controller_pid, signal.SIGCONT)
        if not successful:
            os.kill(launcher_pid, signal.SIGCONT)


if __name__ == '__main__':
    main()
