#!/usr/bin/env python3
"""Prepare an independent MGMap reference, then run the finite RSA campaign."""
import hashlib
import json
import os
import signal
from pathlib import Path
import subprocess
import sys
import time

WORK=Path('/root/MGMap-setup')
MAIN=Path('/root/MultiAngleBlind')
SOURCE=WORK/'source'
LOGS=WORK/'logs'


def read(p):return json.loads(Path(p).read_text())


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()


def write(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(p)


def maptr_finishing():
    status=read(MAIN/'logs/rsa_connectivity_campaign/status.json')
    pid=status.get('model_pid',0)
    live=bool(pid) and Path('/proc/%s'%pid).exists()
    snapshots=MAIN/'dataset/maptr-bevpool/train_invisible_dual_rsa_asymmetric_shared_gp_k3_q400_rsa_connectivity_v1/search'
    return live and len(list(snapshots.glob('*/q400/summary.json')))>=90


def main():
    LOGS.mkdir(exist_ok=True)
    status=LOGS/'campaign_status.json'
    if status.exists():raise RuntimeError('Existing MGMap campaign needs review, not automatic replay')
    cpus=sorted(os.sched_getaffinity(0))[16:20]
    assert len(cpus)==4
    gkt=SOURCE/'projects/mmdet3d_plugin/mgmap/modules/ops/geometric_kernel_attn'
    env=dict(os.environ,PYTHONPATH=':'.join(map(str,[gkt,SOURCE,MAIN])),
             LD_PRELOAD='/usr/local/cuda-11.3/lib64/libcusparse.so.11',
             PATH='/root/maptr-env/bin:'+os.environ['PATH'],OMP_NUM_THREADS='2',
             OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    reference=WORK/'clean_reference'
    running={};handles={}
    try:
        write(status,dict(phase='WAITING_FOR_VERIFIED_WEIGHT',pid=os.getpid(),cpus=cpus))
        transfer=read(WORK/'weight_transfer.json')
        weight=WORK/'mgmap_cam_r50_e30_inference.pth'
        deadline=time.time()+7200
        while not (weight.exists() and weight.stat().st_size==transfer['inference_bytes']):
            if time.time()>deadline:raise RuntimeError('Weight transfer timed out')
            time.sleep(10)
        assert sha(weight)==transfer['inference_sha256']
        for option,logname in [(['--probe-only'],'real_probe.log'),([], 'clean_acquisition.log')]:
            while maptr_finishing():time.sleep(10)
            write(status,dict(phase='REAL_MODEL_PROBE' if option else 'CLEAN_ACQUISITION',pid=os.getpid()))
            with (LOGS/logname).open('w') as out:
                subprocess.run(['taskset','-c',','.join(map(str,cpus[:2])),sys.executable,
                    'tools/prepare_mgmap_rsa.py']+option,cwd=SOURCE,env=env,stdout=out,stderr=subprocess.STDOUT,check=True)
        assert read(WORK/'logs/real_model_probe.json')['status']=='PASS'
        acquisition=read(reference/'acquisition_complete.json')
        assert acquisition['actual_calls']==100
        tokens=read(reference/'search_manifest.json')['tokens']
        old=MAIN/'dataset/maptr-bevpool/train_invisible_dual_rsa_asymmetric_shared_gp_k3_q400'
        common=old/'q100/results/planning'
        same_gt=all(read(reference/'results/map/gt'/(t+'.json'))==read(old/'results/map/gt'/(t+'.json')) for t in tokens)
        plan=reference/'q100/results/planning';plan.mkdir(parents=True,exist_ok=True)
        if same_gt:(plan/'gt').symlink_to(common/'gt',target_is_directory=True)
        completed=set()
        while len(completed)<100:
            for token,process in list(running.items()):
                if process.poll() is None:continue
                handles.pop(token).close()
                if process.returncode:raise RuntimeError('MGMap clean planning failed: '+token)
                trajectories=read(plan/'clean'/(token+'.json'))
                assert len(trajectories)==len(read(MAIN/'dataset/goal_states_asymmetric_lanelet2'/(token+'.json')))
                completed.add(token);del running[token]
            if not maptr_finishing():
                for token in tokens:
                    if len(running)>=2:break
                    if token in completed or token in running:continue
                    used={p.cpu for p in running.values()};cpu=next(c for c in cpus[2:] if c not in used)
                    command=['taskset','-c',str(cpu),sys.executable,str(SOURCE/'tools/plan_mgmap_clean.py'),
                             '--reference',str(reference),'--token',token]
                    if not same_gt:command.append('--also-gt')
                    handles[token]=(LOGS/('clean_plan_'+token+'.log')).open('w')
                    process=subprocess.Popen(command,cwd=MAIN,env=env,stdout=handles[token],stderr=subprocess.STDOUT,start_new_session=True)
                    process.cpu=cpu;running[token]=process
            write(status,dict(phase='CLEAN_PLANNING',completed=len(completed),running=len(running),total=100,
                              actual_model_calls=100,gt_reused_after_exact_comparison=same_gt,pid=os.getpid()))
            time.sleep(5)
        goals=MAIN/'dataset/goal_states_asymmetric_lanelet2'
        old_manifest=read(common/'validated_cache_manifest.json')
        cache=dict(schema=1,role='MGMap clean-only reference; q100 directory is legacy reader compatibility, not a Q100 run',
                   tokens=tokens,clean=sha(reference/'results/map/clean/pts_bbox/nuscmap_results.json'),
                   goals={t:sha(goals/(t+'.json')) for t in tokens},
                   trajectories={'clean':{t:sha(plan/'clean'/(t+'.json')) for t in tokens}},
                   planner={n:sha(MAIN/n) for n in old_manifest['planner']})
        write(plan/'validated_cache_manifest.json',cache)
        sys.path.insert(0,str(MAIN))
        from attack_toolkit.src.search.rsa_connectivity_inputs import prepare_reference
        _,spec=prepare_reference(reference,tokens,goals)
        write(LOGS/'reference_preflight.json',spec)
        while maptr_finishing():time.sleep(10)
        write(status,dict(phase='RSA_SEARCH_AND_PLANNING',pid=os.getpid(),budget=400,frames=100,
                          baseline_calls_charged=100,new_search_forwards=39900))
        with (LOGS/'rsa_campaign.log').open('w') as out:
            subprocess.run(['taskset','-c',','.join(map(str,cpus)),sys.executable,
                'tools/run_rsa_connectivity_campaign.py','--model','mgmap','--reference-root',str(reference)],
                cwd=SOURCE,env=env,stdout=out,stderr=subprocess.STDOUT,check=True)
        write(status,dict(phase='COMPLETE',actual_model_calls=40000,frames=100,finished=time.time()))
    except BaseException as error:
        for process in running.values():
            if process.poll() is None:os.killpg(process.pid,signal.SIGTERM)
        write(status,dict(phase='FAILED',error=str(error),time=time.time()))
        raise


if __name__=='__main__':main()
