#!/usr/bin/env python3
"""Wait for verified prerequisites, then run the two finite-budget workloads."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def atomic_json(path, value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2))
    tmp.replace(path)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--repo',default='/root/MultiAngleBlind')
    parser.add_argument('--venv',default='/root/maptr-env')
    parser.add_argument('--expected-code',required=True)
    parser.add_argument('--checkpoint-bytes',type=int,required=True)
    parser.add_argument('--wait-hours',type=float,default=6)
    args=parser.parse_args()
    repo=Path(args.repo);logs=repo/'logs';logs.mkdir(exist_ok=True)
    status=logs/'shared_gp_status.json'
    lock=logs/'shared_gp_supervisor.lock'
    import fcntl
    handle=lock.open('w')
    fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    checkpoint=repo/'ckpts/maptr_tiny_r50_24e_bevpool.pth'
    expected='77c14027f91dda5cd86a1a6eb3504806cfa9539576ba8dd700989c2956f740d2'
    env=dict(os.environ,PATH=args.venv+'/bin:'+os.environ.get('PATH',''),
             PYTHONPATH=str(repo),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='4')
    deadline=time.time()+args.wait_hours*3600
    last=None
    while time.time()<deadline:
        source=repo/'.source_commit'
        code_ready=source.exists() and source.read_text().strip()==args.expected_code
        weight_sized=checkpoint.exists() and checkpoint.stat().st_size==args.checkpoint_bytes
        environment_ready=(logs/'environment_freeze.txt').is_file()
        data_ready=False
        try:
            tail=(logs/'data_prepare.log').read_text().splitlines()[-1]
            data=json.loads(tail)
            data_ready=data.get('samples')==100 and data.get('required_images')==600 and data.get('missing')==[]
        except (OSError,IndexError,ValueError):pass
        current=dict(phase='PREPARING',code_ready=code_ready,checkpoint_sized=weight_sized,
                     environment_ready=environment_ready,data_ready=data_ready)
        atomic_json(status,dict(current,updated=time.time(),pid=os.getpid()))
        if current!=last:
            print(json.dumps(current),flush=True);last=current
        if all((code_ready,weight_sized,environment_ready,data_ready)):
            digest=hashlib.sha256()
            with checkpoint.open('rb') as f:
                for block in iter(lambda:f.read(1024*1024),b''):digest.update(block)
            if digest.hexdigest()!=expected:
                atomic_json(status,dict(phase='CHECKPOINT_HASH_MISMATCH',updated=time.time()))
                raise RuntimeError('Checkpoint hash mismatch')
            with (logs/'environment_probe.log').open('w') as out:
                probe=subprocess.run([args.venv+'/bin/python','tools/attack.py','--help'],cwd=repo,env=env,stdout=out,stderr=subprocess.STDOUT)
            if probe.returncode:
                atomic_json(status,dict(phase='ENVIRONMENT_PROBE_FAILED',updated=time.time()))
                raise RuntimeError('Inspect logs/environment_probe.log')
            break
        time.sleep(30)
    else:
        atomic_json(status,dict(phase='PREPARATION_TIMEOUT',updated=time.time()))
        raise RuntimeError('Preparation timed out; no experiments started')
    atomic_json(status,dict(phase='RUNNING',code=args.expected_code,checkpoint_sha256=expected,
                           started=time.time(),pid=os.getpid()))
    with (logs/'shared_gp_experiments.log').open('a') as out:
        run=subprocess.run(['bash','run_shared_gp_maptr.sh'],cwd=repo,env=env,stdout=out,stderr=subprocess.STDOUT)
    summary=subprocess.run([args.venv+'/bin/python','tools/summarize_shared_gp.py'],cwd=repo,env=env,capture_output=True,text=True)
    (logs/'shared_gp_measured_results.json').write_text(summary.stdout)
    atomic_json(status,dict(phase='COMPLETE' if run.returncode==0 and summary.returncode==0 else 'FAILED',
                           returncode=run.returncode,summary_returncode=summary.returncode,finished=time.time()))
    if run.returncode:raise RuntimeError('Experiment failed; inspect logs/shared_gp_experiments.log')


if __name__=='__main__':main()
