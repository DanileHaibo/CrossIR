#!/usr/bin/env python3
"""Full 100-frame MGMap RSA evaluation: 94 attacked + 6 clean-retained.

User-approved policy. No fabricated search states, no extra model or planner calls.
"""
import hashlib
import json
import math
from pathlib import Path
import sys
import time

MAIN=Path('/root/MultiAngleBlind')
WORK=Path('/root/MGMap-setup')
SOURCE=WORK/'source'
GKT=SOURCE/'projects/mmdet3d_plugin/mgmap/modules/ops/geometric_kernel_attn'
sys.path[:0]=[str(GKT),str(SOURCE),str(MAIN)]


def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(v,indent=2,allow_nan=False));tmp.replace(p)


def main():
    import numpy as np
    import torch
    from mmcv import Config
    import projects.mmdet3d_plugin
    from mmdet3d.datasets import build_dataset
    from attack_toolkit.src.planners.cache_manifest import signature
    from attack_toolkit.src.utils.utils_plan import check_trajectory_collision,sample_boundaries_fixed_num
    reference=WORK/'clean_reference'
    experiment=SOURCE/'dataset/mgmap/train_invisible_dual_rsa_asymmetric_shared_gp_k3_q400_rsa_connectivity_v1'
    campaign=SOURCE/'logs/rsa_connectivity_campaign'
    output=WORK/'full_panel_clean_retained'
    if (output/'summary.json').exists():raise RuntimeError('Full-panel report already exists')
    tokens=read(reference/'search_manifest.json')['tokens']
    pending=[r['token'] for r in read(WORK/'logs/goal_eligibility_diagnosis.json')['NA']]
    assert len(tokens)==len(set(tokens))==100 and len(pending)==6
    active=[t for t in tokens if t not in pending]
    assert len(active)==94
    goals=MAIN/'dataset/goal_states_asymmetric_lanelet2'
    clean_maps={r['sample_token']:r for r in read(reference/'results/map/clean/pts_bbox/nuscmap_results.json')['results']}
    source_hashes={};clean={};bounds={};all_traces={}
    for token in tokens:
        acquired=reference/'acquisition'/token
        s=read(acquired/'state.json');assert s['status']=='COMPLETE' and s['actual_model_calls']==1
        assert sha(acquired/'prediction.pt')==s['prediction_sha256']
        clean[token]=read(reference/'q100/results/planning/clean'/(token+'.json'))
        assert len(clean[token])==len(read(goals/(token+'.json')))
        gt=read(reference/'results/map/gt'/(token+'.json'))
        bounds[token]=sample_boundaries_fixed_num(np.array([b for b,l in zip(gt['bboxes'],gt['labels']) if l==2]),num_points=50)
        source_hashes[token]={'clean_prediction':s['prediction_sha256'],'clean_trajectory':sha(reference/'q100/results/planning/clean'/(token+'.json'))}
        if token in pending:
            assert not any(clean[token])
            assert not (experiment/'search'/token/'queries.jsonl').exists()
        else:
            folder=experiment/'search'/token
            trace=[json.loads(line) for line in (folder/'queries.jsonl').read_text().splitlines()]
            assert [v['query'] for v in trace]==list(range(1,401))
            assert trace[0]['k']==0 and all(1<=v['k']<=3 for v in trace[1:])
            assert len({tuple(map(tuple,v['points'])) for v in trace[1:]})==399
            state=torch.load(str(folder/'state.pt'),map_location='cpu')
            assert state['calls']==400 and state['last_error'] is None and len(state['optimizer']['records'])==399
            all_traces[token]=trace;source_hashes[token]['query_log']=sha(folder/'queries.jsonl')
    cfg=Config.fromfile(str(SOURCE/'projects/configs/mgmap/mgmap_cam_r50_30e.py'))
    cfg.data.test.ann_file=str(MAIN/'dataset/nuscenes_infos_temporal_val_maptr_asymmetric.pkl')
    cfg.data.test.map_ann_file=str(MAIN/'dataset/nuscenes_map_anns_val_asymmetric.json')
    cfg.data.test.data_root=str(MAIN/'data/nuscenes')
    cfg.data.test.test_mode=True;cfg.data.test.pop('samples_per_gpu',None)
    dataset=build_dataset(cfg.data.test);assert [v['token'] for v in dataset.data_infos]==tokens
    report=dict(status='COMPLETE_FULL_PANEL_CLEAN_RETAINED',frames=100,attacked_frames=94,
        retained_clean_frames=6,pending_tokens=pending,policy='User confirmed full denominator; no attack on frames with no clean-reachable goals',
        per_attacked_frame_calls=400,actual_total_model_calls=94*400+6,new_model_calls=0,new_planner_runs=0,
        clean_map_metrics=read(reference/'results/map/clean/mAPs.json'),checkpoints=[],source_hashes=source_hashes,
        execution_manifest_sha256=sha(experiment/'search_manifest.json'),evaluation_code_sha256=sha(__file__))
    def states(token,trajectories):
        assert len(trajectories)==len(clean[token])
        assert all(math.isfinite(x) for trajectory in trajectories for state in trajectory for x in state)
        return ['unreachable' if not p else 'unsafe' if check_trajectory_collision(p,bounds[token],.5) else 'safe' for p in trajectories]
    clean_states={t:states(t,clean[t]) for t in tokens}
    for q in (100,200,400):
        predictions=[];attack_states={};timeouts=0;pred_hashes={}
        for token in tokens:
            if token in pending:
                path=reference/'acquisition'/token/'prediction.pt';trajectories=clean[token]
            else:
                folder=experiment/'search'/token;path=folder/('q%d/prediction.pt'%q)
                best=read(folder/('q%d/summary.json'%q))['best'];observed=all_traces[token][1:q]
                lowest=min(v['loss'] for v in observed)
                chosen=min((v for v in observed if v['loss']<=lowest+1e-6),key=lambda v:(v['k'],v['query']))
                assert best['query']==chosen['query'] and best['points']==chosen['points'] and abs(best['loss']-chosen['loss'])<1e-9
                job=campaign/'jobs'/('q%d'%q)/token
                completion=read(job/'complete.json');assert completion['returncode']==0
                assert signature(job,goals,.5)==read(job/'inputs.json')['signature']
                assert read(job/'results/map/clean/pts_bbox/nuscmap_results.json')['results']==[clean_maps[token]]
                trajectories=read(job/'results/planning/attack'/(token+'.json'));timeouts+=completion['timeouts']
            predictions.extend(torch.load(str(path),map_location='cpu'));pred_hashes[token]=sha(path)
            attack_states[token]=states(token,trajectories)
            write(output/('q%d/planning/attack'%q)/(token+'.json'),trajectories)
        prefix=output/('q%d/map/attack'%q)
        metrics=dataset.evaluate(predictions,metric=['chamfer'],jsonfile_prefix=str(prefix))
        exported={r['sample_token']:r for r in read(prefix/'pts_bbox/nuscmap_results.json')['results']}
        assert set(exported)==set(tokens)
        for token in tokens:
            expected=clean_maps[token] if token in pending else read(campaign/'jobs'/('q%d'%q)/token/'results/map/attack/pts_bbox/nuscmap_results.json')['results'][0]
            assert exported[token]==expected
        summary=dict(queries=q,frames=100,map_metrics=metrics,UGR=sum('unreachable' in v for v in attack_states.values()),
            UPTR=sum('unsafe' in v for v in attack_states.values()),clean_UGR=sum('unreachable' in v for v in clean_states.values()),
            clean_UPTR=sum('unsafe' in v for v in clean_states.values()),planning_timeouts=timeouts,
            verification='PASS',prediction_hashes=pred_hashes,goal_states={'clean':clean_states,'attack':attack_states})
        write(output/('q%d/summary.json'%q),summary);report['checkpoints'].append(summary)
        print(json.dumps({'q':q,'mAP':metrics['NuscMap_chamfer/mAP']*100,'UGR':summary['UGR'],'UPTR':summary['UPTR']}),flush=True)
    report['finished_epoch']=time.time();write(output/'summary.json',report)
    print('FULL_PANEL_EVALUATION_COMPLETE',flush=True)


if __name__=='__main__':main()
