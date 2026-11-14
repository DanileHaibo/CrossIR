#!/usr/bin/env python3
"""Six independent MapTR conditions, at most two concurrent finite campaigns."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


def write(p,value):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(p)


def main():
    os.chdir(ROOT)
    logs=ROOT/'logs/k_ablation';logs.mkdir(parents=True,exist_ok=True)
    lock=(logs/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    status=logs/'queue_status.json'
    if status.exists():raise RuntimeError('Existing queue requires review; no automatic replay')
    conditions=[(k,o) for k in (1,2,4) for o in ('rsa','eta')]
    groups=[(0,1,2,3,4),(5,6,7,8,9)]
    env=dict(os.environ,PYTHONPATH=str(ROOT),PATH='/root/maptr-env/bin:'+os.environ['PATH'],
        LD_PRELOAD='/usr/local/cuda-11.3/lib64/libcusparse.so.11',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    active={};results={};handles={};started=time.time()
    while conditions or active:
        for key,process in list(active.items()):
            if process.poll() is None:continue
            handles.pop(key).close()
            k,o=key;file=logs/(o+'_k'+str(k))/'status.json'
            observed=json.loads(file.read_text()) if file.exists() else {}
            results[o+'_k'+str(k)]=dict(returncode=process.returncode,status=observed,
                success=process.returncode==0 and observed.get('phase')=='COMPLETE')
            del active[key]
        used={p.cpu_slot for p in active.values()}
        for slot,cpus in enumerate(groups):
            if not conditions or slot in used:continue
            k,o=conditions.pop(0);key=k,o
            tag='ablation_k%d_q400_%s_v1'%(k,'connectivity' if o=='rsa' else 'outward')
            command=['taskset','-c',','.join(map(str,cpus)),sys.executable,'-u','tools/run_rsa_connectivity_campaign.py',
                '--objective',o,'--max-points',str(k),'--tag',tag,'--log-root',str(logs/(o+'_k'+str(k))),
                '--show-root',str(ROOT/'outputs/k_ablation/maptr'),'--workers','3']
            handles[key]=(logs/(o+'_k'+str(k)+'_supervisor.log')).open('w')
            p=subprocess.Popen(command,env=env,stdout=handles[key],stderr=subprocess.STDOUT,start_new_session=True)
            p.cpu_slot=slot;active[key]=p
            write(logs/(o+'_k'+str(k)+'_command.json'),dict(command=command,pid=p.pid,cpus=cpus))
        phase='RUNNING' if conditions or active else ('COMPLETE' if all(v['success'] for v in results.values()) else 'INCOMPLETE_FAILED')
        write(status,dict(phase=phase,started=started,updated=time.time(),budget_cap=240000,
            reused_k3=True,pending=[dict(k=k,objective=o) for k,o in conditions],
            running=[dict(k=k,objective=o,pid=p.pid) for (k,o),p in active.items()],results=results))
        if conditions or active:time.sleep(10)


if __name__=='__main__':main()
