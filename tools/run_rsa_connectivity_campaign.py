#!/usr/bin/env python3
"""One finite RSA campaign: verify two real calls, search, offline planning, audit."""
import contextlib
import argparse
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

TAG = 'shared_gp_k3_q400_rsa_connectivity_v1'


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def main():
    os.chdir(REPO)
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--model',choices=('maptr','mgmap'),default='maptr')
    parser.add_argument('--reference-root',type=Path)
    parser.add_argument('--defer-ineligible',action='store_true')
    parser.add_argument('--objective',choices=('rsa','eta'),default='rsa')
    parser.add_argument('--max-points',type=int,choices=(1,2,3,4),default=3)
    parser.add_argument('--tag')
    parser.add_argument('--log-root',type=Path)
    parser.add_argument('--show-root',type=Path)
    parser.add_argument('--workers',type=int)
    args=parser.parse_args()
    run_tag=args.tag or TAG
    objective=args.objective
    root = args.log_root or REPO/'logs/rsa_connectivity_campaign'
    root.mkdir(parents=True, exist_ok=True)
    lock = (root/'lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (root/'status.json').exists():
        raise RuntimeError('Existing campaign requires review; no automatic replay')
    model_dir='mgmap' if args.model=='mgmap' else 'maptr-bevpool'
    show_root=args.show_root or REPO/('dataset/'+model_dir)
    ex = show_root/('train_invisible_dual_'+objective+'_asymmetric_'+run_tag)
    old = args.reference_root or REPO/'dataset/maptr-bevpool/train_invisible_dual_rsa_asymmetric_shared_gp_k3_q400'
    common = old/'q100/results/planning'
    goals = REPO/'dataset/goal_states_asymmetric_lanelet2'
    tokens = read(old/'search_manifest.json')['tokens']
    cpus = sorted(os.sched_getaffinity(0))
    quota = Path('/sys/fs/cgroup/cpu.max')
    capacity = len(cpus)
    if quota.exists():
        q, p = quota.read_text().split()
        if q != 'max':
            capacity = min(capacity, int(q)//int(p))
    workers = args.workers or min(8, capacity//2)
    assert 1<=workers<capacity
    model_cpus, planner_cpus = cpus[:capacity-workers], cpus[capacity-workers:capacity]
    os.sched_setaffinity(0, model_cpus)
    env = dict(os.environ, PYTHONPATH=str(REPO), OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='4')
    model_log = (root/'search.log').open('w')
    command=([sys.executable,'tools/prepare_mgmap_rsa.py','--search'] if args.model=='mgmap'
             else ['bash', 'run_shared_gp_rsa_connectivity.sh'])
    if args.model=='maptr' and (args.tag is not None or objective!='rsa' or args.max_points!=3):
        command=['bash','run_shared_gp_ablation.sh',objective,str(args.max_points),run_tag,str(show_root)]
    if args.defer_ineligible:
        assert args.model=='mgmap'
        command.append('--defer-ineligible')
    model = subprocess.Popen(command, env=env, stdout=model_log, stderr=subprocess.STDOUT,start_new_session=True)
    write(root/'run.json', dict(pid=os.getpid(), model_pid=model.pid, code=(REPO/'.source_commit').read_text().strip(),
          started=time.time(), tokens=tokens, budget=400, checkpoints=[100,200,400],
          objective=objective,max_points=args.max_points,tag=run_tag,
          model_cpus=model_cpus, planner_cpus=planner_cpus))
    running, completed, handles = {}, set(), {}
    released = False
    dataset = None
    model_paused=False
    try:
        while len(completed) < 300 or model.poll() is None:
            if model.poll() is not None and model.returncode:
                raise RuntimeError('Real model process failed; inspect search.log')
            probe = ex/'integration_probe.json'
            if not released and probe.exists():
                import torch
                from attack_toolkit.src.search.rsa_connectivity_inputs import prepare_reference
                from attack_toolkit.src.search.rsa_connectivity import VERSION
                value = read(probe)
                token = tokens[0]
                assert value['token'] == token and value['calls'] == 2 and value['pending'] is None
                rows = [json.loads(s) for s in (ex/'search'/token/'queries.jsonl').read_text().splitlines()]
                assert [r['query'] for r in rows] == [1,2] and [r['k'] for r in rows] == [0,1]
                assert all(math.isfinite(r['loss']) for r in rows)
                if objective=='rsa':assert all(r['loss_version']==VERSION and 0<=r['loss']<=1 for r in rows)
                assert all(r['k']<=args.max_points for r in rows)
                state = torch.load(str(ex/'search'/token/'state.pt'), map_location='cpu')
                assert state['calls']==2 and state['last_error'] is None and len(state['optimizer']['records'])==1
                assert state['optimizer']['max_points']==args.max_points
                if objective=='rsa':
                    if args.defer_ineligible:
                        from tools.mgmap_deferred_adapter import DeferredReference
                        contexts,_=DeferredReference().prepare(old,tokens,goals)
                    else:contexts, _ = prepare_reference(old, tokens, goals)
                for prediction, logged in [(state['clean'], rows[0]), (state['best_predictions'][1], rows[1])]:
                    b = prediction[0]['pts_bbox']
                    if objective=='rsa':
                        checked = contexts[token].score((b['pts_3d'].numpy(), b['scores_3d'].numpy(), b['labels_3d'].numpy()),
                                                        verify_clean=logged['k']==0)['loss']
                    else:
                        from mmdetection3d.mmdet3d.apis.train_shared_gp_attack import scene_geometry
                        from attack_toolkit.src.utils.utils_attack import find_best_matching_boundary,outward_inward_loss_interpolated
                        div,ref,comp,target,mode=scene_geometry(token,'eta')
                        gt=torch.as_tensor(div)
                        keep=(b['scores_3d']>.3)&(b['labels_3d']==2)
                        boundary=find_best_matching_boundary(b['pts_3d'][keep],gt,device='cpu')
                        if boundary is None:checked=20. if logged['k']==0 else -20.
                        else:
                            if boundary[:,1].max()>0:boundary=boundary[boundary[:,1]>0]
                            checked=float(outward_inward_loss_interpolated(boundary,gt,torch.as_tensor(target),torch.as_tensor(ref)).item())
                    assert abs(checked-logged['loss']) < 1e-5
                assert value['manifest_sha256']==sha(ex/'search_manifest.json')
                write(root/'integration_check.json', dict(status='PASS', calls_used=2, token=token, records=rows,
                                                         manifest_sha256=value['manifest_sha256']))
                write(ex/'integration_release.json', dict(manifest_sha256=value['manifest_sha256']))
                released = True
                from mmcv import Config
                from mmdet3d.datasets import build_dataset
                import projects.mmdet3d_plugin
                cfg = Config.fromfile('projects/configs/mgmap/mgmap_cam_r50_30e.py' if args.model=='mgmap'
                                      else 'projects/configs/maptr/maptr_tiny_r50_24e_bevpool_asymmetric.py')
                if args.model=='mgmap':
                    cfg.data.test.ann_file='/root/MultiAngleBlind/dataset/nuscenes_infos_temporal_val_maptr_asymmetric.pkl'
                    cfg.data.test.map_ann_file='/root/MultiAngleBlind/dataset/nuscenes_map_anns_val_asymmetric.json'
                    cfg.data.test.data_root='/root/MultiAngleBlind/data/nuscenes'
                    cfg.data.test.pop('samples_per_gpu',None)
                cfg.data.test.test_mode = True
                dataset = build_dataset(cfg.data.test)
                info = {i['token']:i for i in dataset.data_infos}
            for key, process in list(running.items()):
                if process.poll() is None:
                    continue
                q, token = key
                dest = root/'jobs'/('q%d'%q)/token
                handles.pop(key).close()
                text = (dest/'planner.log').read_text()
                if process.returncode or 'Error during planning:' in text or 'Traceback (most recent call last):' in text:
                    raise RuntimeError('Planner failed: '+str(dest))
                assert signature(dest, goals, .5)==read(dest/'inputs.json')['signature']
                assert (dest/'results/planning/summary.json').exists()
                for kind in ('gt','clean','attack'):
                    trajectories = read(dest/'results/planning'/kind/(token+'.json'))
                    assert len(trajectories)==len(read(goals/(token+'.json')))
                    assert all(math.isfinite(x) for t in trajectories for s in t for x in s)
                    target = ex/('q%d/results/planning'%q)/kind/(token+'.json')
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(dest/'results/planning'/kind/(token+'.json'), target)
                write(dest/'complete.json', dict(returncode=0, timeouts=text.count('Planning timed out after')))
                completed.add(key)
                del running[key]
            maptr_finishing=False
            if args.model=='mgmap':
                first=Path('/root/MultiAngleBlind')
                try:
                    ms=read(first/'logs/rsa_connectivity_campaign/status.json')
                    mpid=ms.get('model_pid',0)
                    model_live=mpid and Path('/proc/%s'%mpid).exists()
                    count=len(list((first/('dataset/maptr-bevpool/train_invisible_dual_rsa_asymmetric_'+TAG+'/search')).glob('*/q400/summary.json')))
                    maptr_finishing=model_live and count>=90
                    if model_live and count==100 and model.poll() is None and not model_paused:
                        os.killpg(model.pid,signal.SIGSTOP);model_paused=True
                    if not model_live and model_paused:
                        os.killpg(model.pid,signal.SIGCONT);model_paused=False
                except FileNotFoundError:
                    pass
            if released and not maptr_finishing:
                for token in tokens:
                    folder = ex/'search'/token
                    gt = ex/'results/map/gt'/(token+'.json')
                    if not (folder/'q400/prediction.pt').exists() or not gt.exists():
                        continue
                    for q in (100,200,400):
                        key = q,token
                        if key in completed or key in running or len(running)>=workers:
                            continue
                        dest = root/'jobs'/('q%d'%q)/token
                        mp = dest/'results/map'
                        if dest.exists():
                            raise RuntimeError('Unreviewed prior planning job: '+str(dest))
                        mp.mkdir(parents=True)
                        dataset.data_infos = [info[token]]
                        state = torch.load(str(folder/'state.pt'),map_location='cpu')
                        assert state['calls']==400 and state['last_error'] is None
                        with contextlib.redirect_stdout(io.StringIO()):
                            dataset.format_results(state['clean'],jsonfile_prefix=str(mp/'clean'))
                            dataset.format_results(torch.load(str(folder/('q%d/prediction.pt'%q)),map_location='cpu'),
                                                   jsonfile_prefix=str(mp/'attack'))
                        (mp/'gt').mkdir()
                        shutil.copyfile(gt,mp/'gt'/(token+'.json'))
                        used = {p.cpu for p in running.values()}
                        cpu = next(c for c in planner_cpus if c not in used)
                        command = ['taskset','-c',str(cpu),sys.executable,'-u','attack_toolkit/src/planners/HybridAStar_planner.py',
                                   '--dataset','asymmetric','--root_dir',str(dest),'--goal_states_dir',str(goals),
                                   '--gt_traj_dir',str(common/'gt'),'--clean_traj_dir',str(common/'clean'),
                                   '--collision_threshold','.5','--attack-options','attack.type=invisible_dual',
                                   'attack.loss='+objective,'attack.dataset=asymmetric','attack.tag='+run_tag]
                        write(dest/'inputs.json',dict(signature=signature(dest,goals,.5),command=command))
                        handles[key]=(dest/'planner.log').open('w')
                        process=subprocess.Popen(command,env=env,stdout=handles[key],stderr=subprocess.STDOUT)
                        process.cpu=cpu
                        running[key]=process
            write(root/'status.json',dict(phase='SEARCH_AND_PLANNING' if released else 'REAL_MODEL_PROBE',
                  model_pid=model.pid, integration_passed=released, planning_complete=len(completed),
                  planning_running=len(running), updated=time.time()))
            time.sleep(5)
        model_log.close()
        for q in (100,200,400):
            qr=ex/('q%d'%q)
            for kind in ('clean','attack'):
                all_maps=read(qr/('results/map/'+kind+'/pts_bbox/nuscmap_results.json'))['results']
                by_token={r['sample_token']:r for r in all_maps}
                assert set(by_token)==set(tokens) and len(all_maps)==100
                for token in tokens:
                    single=read(root/'jobs'/('q%d'%q)/token/('results/map/'+kind+'/pts_bbox/nuscmap_results.json'))['results']
                    assert single==[by_token[token]], (q,token,kind)
            publish(qr,goals,.5)
            with (root/('aggregate_q%d.log'%q)).open('w') as out:
                subprocess.run([sys.executable,'attack_toolkit/src/planners/HybridAStar_planner.py','--dataset','asymmetric',
                    '--root_dir',str(qr),'--goal_states_dir',str(goals),'--gt_traj_dir',str(common/'gt'),
                    '--clean_traj_dir',str(common/'clean'),'--collision_threshold','.5','--attack-options',
                    'attack.type=invisible_dual','attack.loss='+objective,'attack.dataset=asymmetric','attack.tag='+run_tag],
                    env=env,stdout=out,stderr=subprocess.STDOUT,check=True)
        with (root/'audit.log').open('w') as out:
            subprocess.run([sys.executable,'tools/audit_shared_gp.py','--root',str(show_root),'--tag',run_tag,'--objectives',objective,'--require-complete',
                            '--output',str(root/'full_audit.json')],env=env,stdout=out,stderr=subprocess.STDOUT,check=True)
        write(root/'status.json',dict(phase='COMPLETE',planning_complete=300,formal_calls=40000,finished=time.time()))
    except BaseException as error:
        try:
            os.killpg(model.pid,signal.SIGTERM)
            if model_paused:os.killpg(model.pid,signal.SIGCONT)
        except ProcessLookupError:
            pass
        for process in running.values():
            process.terminate()
        write(root/'status.json',dict(phase='FAILED',error=str(error),time=time.time(),planning_complete=len(completed)))
        raise


if __name__=='__main__':
    main()
