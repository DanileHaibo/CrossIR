#!/usr/bin/env python3
"""Resume a clean RSA checkpoint after the RNG-equivalent sampler speed fix.

The old model remains stopped until finalization. This prevents any duplicate
queries; its original shell is replaced only after all cached inputs are ready.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--overlay-code', required=True)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    os.chdir(repo)
    logs = repo/'logs'
    handle = (logs/'rsa_resume.lock').open('w')
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status = logs/'shared_gp_rsa_resume_status.json'
    assert not status.exists(), 'Prior resume attempt requires explicit review'
    pause = read(logs/'rsa_sampler_pause.json')
    old_pid = pause['pid']
    assert pause['no_pending_evaluation']
    assert Path('/proc/%d/stat'%old_pid).read_text().split()[2] == 'T'
    proof = read(logs/'sampler_actual_state_equivalence.json')
    assert proof['status'] == 'PASS' and proof['calls'] == pause['calls']
    assert proof['optimized_module_sha256'] == sha('attack_toolkit/src/search/shared_gp.py')
    run = read(logs/'shared_gp_planning/run.json')
    controller, launcher = run['held_parents']
    base = read('dataset/maptr-bevpool/train_invisible_dual_rsa_asymmetric_shared_gp_k3_q400/search_manifest.json')['code']
    env = dict(os.environ, PYTHONPATH=str(repo), OMP_NUM_THREADS='4',
               OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               LD_PRELOAD='/usr/local/cuda-11.3/lib64/libcusparse.so.11')
    provenance = dict(base_code=base, performance_overlay=args.overlay_code,
                      resume_checkpoint=pause, started=time.time(), pid=os.getpid(),
                      equivalence_proof=proof,
                      source_hashes={p: sha(p) for p in (
                          'attack_toolkit/src/search/shared_gp.py',
                          'mmdetection3d/mmdet3d/apis/train_shared_gp_attack.py',
                          'tests/test_shared_gp.py', 'tools/resume_shared_gp_rsa.py')})
    write(logs/'rsa_sampler_execution_segment.json', provenance)
    write(status, dict(phase='VERIFYING_EQUIVALENCE', **provenance))
    try:
        with (logs/'sampler_equivalence_tests.log').open('w') as out:
            subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests',
                            '-p', 'test_shared_gp.py'], env=env, stdout=out,
                           stderr=subprocess.STDOUT, check=True)
        command = [sys.executable, '-u', 'tools/attack.py',
                   'projects/configs/maptr/maptr_tiny_r50_24e_bevpool_asymmetric.py',
                   'ckpts/maptr_tiny_r50_24e_bevpool.pth',
                   '--attack_config_file', 'attack_toolkit/configs/attack_cfg.yaml',
                   '--attack-options', 'attack.type=invisible_dual', 'attack.loss=rsa',
                   'attack.dataset=asymmetric', 'attack.tag=shared_gp_k3_q400',
                   'attack.shared_gp.enabled=True', 'attack.shared_gp.budget=400',
                   'attack.shared_gp.initial=36', 'attack.shared_gp.seed=0',
                   'attack.shared_gp.rsa_domain_fallback=legacy', '--show-dir',
                   'dataset/maptr-bevpool', '--device-id', '0', '--seed', '0', '--eval', 'chamfer']
        write(status, dict(phase='RSA_RESUMING', **provenance, command=command))
        with (logs/'shared_gp_rsa_resumed.log').open('w') as out:
            subprocess.run(command, env=env, stdout=out, stderr=subprocess.STDOUT, check=True)
        folder = Path('dataset/maptr-bevpool/train_invisible_dual_rsa_asymmetric_shared_gp_k3_q400/search')/pause['token']
        trace = (folder/'queries.jsonl').read_bytes()
        assert trace.startswith((logs/'rsa_sampler_pause'/pause['token']/'queries_before_fix.jsonl').read_bytes())
        next_row = json.loads(trace.splitlines()[pause['calls']])
        point_tuple = tuple(tuple(p) for p in next_row['points'])
        assert hashlib.sha256(repr(point_tuple).encode()).hexdigest() == proof['next_proposal_sha256']
        write(status, dict(phase='WAITING_FOR_PLANNING', **provenance))
        while True:
            planning = read(logs/'shared_gp_planning/status.json')
            if planning['phase'] == 'FAILED':
                raise RuntimeError('Offline planning failed; inspect its retained cases')
            if planning['phase'] == 'CACHES_READY':
                break
            time.sleep(5)
        deadline = time.time()+60
        while Path('/proc/%d/stat'%controller).exists() and Path(
                '/proc/%d/stat'%controller).read_text().split()[2] != 'Z':
            if time.time() > deadline:
                raise RuntimeError('ETA controller did not finish its normal release')
            time.sleep(.2)
        assert read(logs/'eta_parallel_status.json')['phase'] == 'COMPLETE'

        # The stopped old RSA must never evaluate another candidate. Retire its
        # quiescent serial wrapper, retaining the wrapper's final status/log.
        assert Path('/proc/%d/stat'%old_pid).read_text().split()[2] == 'T'
        write(logs/'scheduler_handover.json', dict(reason='RNG-equivalent sampler resume',
              old_model=old_pid, old_launcher=launcher, query_budget_reset=False,
              model_cache_complete=True, time=time.time()))
        os.kill(launcher, signal.SIGSTOP)
        children = Path('/proc/%d/task/%d/children'%(old_pid,old_pid))
        for child in children.read_text().split() if children.exists() else []:
            try:
                os.kill(int(child), signal.SIGTERM)
            except ProcessLookupError:
                pass
        os.kill(old_pid, signal.SIGKILL)
        os.kill(launcher, signal.SIGTERM)
        os.kill(launcher, signal.SIGCONT)
        supervisor_lock = (logs/'shared_gp_supervisor.lock').open('w')
        deadline = time.time()+60
        while True:
            try:
                fcntl.flock(supervisor_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.time() > deadline:
                    raise RuntimeError('Original supervisor did not release its lock')
                time.sleep(.5)
        write(logs/'scheduler_handover_previous_status.json', read(logs/'shared_gp_status.json'))
        write(logs/'shared_gp_status.json', dict(phase='FINALIZING', **provenance))
        write(status, dict(phase='FINALIZING', **provenance))
        common = Path('dataset/maptr-bevpool/train_invisible_dual_rsa_asymmetric_shared_gp_k3_q400/q100/results/planning')
        with (logs/'shared_gp_finalization.log').open('w') as out:
            for objective in ('rsa', 'eta'):
                exp = Path('dataset/maptr-bevpool')/('train_invisible_dual_'+objective+'_asymmetric_shared_gp_k3_q400')
                for q in (100, 200, 400):
                    qroot = exp/('q%d'%q)
                    subprocess.run([sys.executable, '-u', 'attack_toolkit/src/planners/HybridAStar_planner.py',
                        '--dataset', 'asymmetric', '--root_dir', str(qroot),
                        '--goal_states_dir', 'dataset/goal_states_asymmetric_lanelet2',
                        '--gt_traj_dir', str(common/'gt'), '--clean_traj_dir', str(common/'clean'),
                        '--collision_threshold', '.5', '--attack-options', 'attack.type=invisible_dual',
                        'attack.loss='+objective, 'attack.dataset=asymmetric',
                        'attack.tag=shared_gp_k3_q400'], env=env, stdout=out,
                        stderr=subprocess.STDOUT, check=True)
            subprocess.run([sys.executable, 'tools/audit_shared_gp.py', '--require-complete',
                            '--output', 'logs/shared_gp_full_audit.json'], env=env,
                           stdout=out, stderr=subprocess.STDOUT, check=True)
        summary = subprocess.run([sys.executable, 'tools/summarize_shared_gp.py'], env=env,
                                 capture_output=True, text=True, check=True)
        measured = json.loads(summary.stdout)
        assert len(measured) == 6 and all(r['status'] == 'COMPLETE' for r in measured)
        write(logs/'shared_gp_measured_results.json', measured)
        write(logs/'shared_gp_status.json', dict(phase='COMPLETE', **provenance,
                                               finished=time.time(), formal_calls=80000))
        write(status, dict(phase='COMPLETE', **provenance, finished=time.time()))
    except BaseException as error:
        write(status, dict(phase='FAILED', **provenance, error=str(error), time=time.time()))
        raise


if __name__ == '__main__':
    main()
