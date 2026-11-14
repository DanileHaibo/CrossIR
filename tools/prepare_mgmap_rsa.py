#!/usr/bin/env python3
"""MGMap-only clean acquisition, counted as call 1 of each 400-call run.

Run in an isolated MGMap plugin directory; never install into MapTR's environment.
The search reuses these exact predictions once, rather than running clean twice.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):digest.update(chunk)
    return digest.hexdigest()


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--main-repo',type=Path,default=Path('/root/MultiAngleBlind'))
    parser.add_argument('--workspace',type=Path,default=Path('/root/MGMap-setup'))
    parser.add_argument('--search',action='store_true')
    parser.add_argument('--probe-only',action='store_true')
    parser.add_argument('--defer-ineligible',action='store_true')
    args=parser.parse_args()
    root=args.main_repo; work=args.workspace; plugin=work/'source'
    gkt=plugin/'projects/mmdet3d_plugin/mgmap/modules/ops/geometric_kernel_attn'
    sys.path[:0]=[str(gkt),str(plugin),str(root)]
    os.chdir(plugin)
    import numpy as np
    import torch
    from mmcv import Config,ConfigDict
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint,wrap_fp16_model
    from mmdet.apis import set_random_seed
    import projects.mmdet3d_plugin
    from mmdet3d.datasets import build_dataset
    from mmdet3d.models import build_model
    from projects.mmdet3d_plugin.datasets.builder import build_dataloader
    from attack_toolkit.src.search.rsa_connectivity_inputs import prepare_reference
    set_random_seed(0)
    checkpoint=work/'mgmap_cam_r50_e30_inference.pth'
    transfer=json.loads((work/'weight_transfer.json').read_text())
    assert checkpoint.stat().st_size==transfer['inference_bytes'] and sha(checkpoint)==transfer['inference_sha256'],'Checkpoint transfer incomplete'
    cfg=Config.fromfile(str(plugin/'projects/configs/mgmap/mgmap_cam_r50_30e.py'))
    cfg.model.train_cfg=None
    cfg.model.pretrained=None
    cfg.model.video_test_mode=False
    cfg.data.test.ann_file=str(root/'dataset/nuscenes_infos_temporal_val_maptr_asymmetric.pkl')
    cfg.data.test.map_ann_file=str(root/'dataset/nuscenes_map_anns_val_asymmetric.json')
    cfg.data.test.data_root=str(root/'data/nuscenes')
    cfg.data.test.test_mode=True
    cfg.data.test.pop('samples_per_gpu',None)
    dataset=build_dataset(cfg.data.test)
    tokens=[v['token'] for v in dataset.data_infos]
    assert len(tokens)==100 and set(tokens)==set((root/'dataset/sample_tokens_asymmetric.txt').read_text().split())
    loader=build_dataloader(dataset,samples_per_gpu=1,workers_per_gpu=0,dist=False,shuffle=False,seed=0)
    reference=work/'clean_reference'
    identity=dict(tokens=tokens,checkpoint_sha256=sha(checkpoint),official_weight=transfer,
                  infos_sha256=sha(cfg.data.test.ann_file),annotations_sha256=sha(cfg.data.test.map_ann_file),
                  role='MGMap clean acquisition; one actual forward per frame, charged inside Q=400',
                  config_sha256=hashlib.sha256(cfg.pretty_text.encode()).hexdigest())
    manifest=reference/'search_manifest.json'
    if manifest.exists():
        assert json.loads(manifest.read_text())==identity,'Acquisition inputs changed'
    elif args.search:
        raise RuntimeError('Clean acquisition and clean planning are required before search')
    else:write(manifest,identity)
    model=build_model(cfg.model,test_cfg=cfg.get('test_cfg'))
    if cfg.get('fp16') is not None:wrap_fp16_model(model)
    # This vendored MGMap marks the official checkpoint's static grid buffer
    # nonpersistent. Validate its exact values, then include it in strict load.
    key='pts_bbox_head.transformer.encoder.layers.0.attentions.1.attention.grid_offsets'
    payload=torch.load(str(checkpoint),map_location='cpu')
    attention=dict(model.named_modules())[key.rsplit('.',1)[0]]
    assert torch.equal(payload['state_dict'][key],attention.grid_offsets),'Official grid offsets differ from configured kernel'
    attention._non_persistent_buffers_set.discard('grid_offsets')
    del payload
    print('Official static grid_offsets verified; strict parameter loading retained',flush=True)
    load_checkpoint(model,str(checkpoint),map_location='cpu',strict=True)
    model=MMDataParallel(model.cuda(0),device_ids=[0]);model.eval()
    if args.search:
        deferred=None
        if args.defer_ineligible:
            from tools.mgmap_deferred_adapter import DeferredReference
            deferred=DeferredReference(work)
            deferred.prepare(reference,tokens,root/'dataset/goal_states_asymmetric_lanelet2')
        else:prepare_reference(reference,tokens,root/'dataset/goal_states_asymmetric_lanelet2')
        cfg.attack=ConfigDict(type='invisible_dual',loss='rsa',dataset='asymmetric',
            tag='shared_gp_k3_q400_rsa_connectivity_v1',shared_gp=ConfigDict(enabled=True,
            budget=400,initial=36,seed=0,rsa_domain_fallback='legacy',rsa_loss='ego_connectivity_v1',
            rsa_clean_reference=str(reference),integration_probe=True,
            clean_acquisition_manifest_sha256=sha(manifest)))
        if deferred:cfg.attack.shared_gp.deferred_goal_tokens=deferred.pending
        output=plugin/'dataset/mgmap/train_invisible_dual_rsa_asymmetric_shared_gp_k3_q400_rsa_connectivity_v1'
        class ReuseAcquiredClean:
            module=model.module
            seen=set()
            def parameters(self):return model.parameters()
            def eval(self):model.eval()
            def __call__(self,**data):
                token=data['img_metas'][0].data[0][0]['sample_idx']
                if token not in self.seen:
                    self.seen.add(token)
                    state=torch.load(str(output/'search'/token/'state.pt'),map_location='cpu')
                    if state['calls']==1 and state['clean'] is None and not state['optimizer']['records']:
                        acquired=json.loads((reference/'acquisition'/token/'state.json').read_text())
                        assert acquired['actual_model_calls']==1 and acquired['status']=='COMPLETE'
                        path=reference/'acquisition'/token/'prediction.pt'
                        assert sha(path)==acquired['prediction_sha256']
                        return torch.load(str(path),map_location='cpu')
                return model(**data)
        spec=importlib.util.spec_from_file_location('shared_gp_pinned',root/'mmdetection3d/mmdet3d/apis/train_shared_gp_attack.py')
        api=importlib.util.module_from_spec(spec);spec.loader.exec_module(api)
        if deferred:
            deferred.install(api,output)
            loader=deferred.filter_loader(loader)
        clean_link=output/'results/map/clean';clean_link.parent.mkdir(parents=True,exist_ok=True)
        if not clean_link.exists():clean_link.symlink_to(reference/'results/map/clean',target_is_directory=True)
        results,clean=api.single_gpu_attack_shared_gp(ReuseAcquiredClean(),loader,cfg,str(output),str(checkpoint))
        if deferred:
            results=[p for t in tokens for p in torch.load(str(output/'search'/t/'q400/prediction.pt'),map_location='cpu')]
            clean=[p for t in tokens for p in torch.load(str(reference/'acquisition'/t/'prediction.pt'),map_location='cpu')]
            assert len(results)==len(clean)==100
        if not (reference/'results/map/clean/mAPs.json').exists():
            metrics=dataset.evaluate(clean,metric=['chamfer'],jsonfile_prefix=str(reference/'clean_metrics/export'))
            write(reference/'results/map/clean/mAPs.json',metrics)
        return
    predictions=[]
    for data in loader:
        meta=data['img_metas'][0].data[0][0]; token=meta['sample_idx']
        folder=reference/'acquisition'/token;state_path=folder/'state.json'
        if state_path.exists():
            state=json.loads(state_path.read_text())
            if state['status']!='COMPLETE':raise RuntimeError('Unresolved charged clean forward: '+token)
            path=folder/'prediction.pt';assert sha(path)==state['prediction_sha256']
            prediction=torch.load(str(path),map_location='cpu')
        else:
            write(state_path,dict(status='PENDING',actual_model_calls=1,token=token,time=time.time()))
            model.module.prev_frame_info=dict(prev_bev=None,scene_token=None,prev_pos=0,prev_angle=0)
            try:
                with torch.no_grad():prediction=model(return_loss=False,rescale=True,**data)
                def cpu(value):
                    if isinstance(value,torch.Tensor):return value.detach().cpu()
                    if isinstance(value,dict):return {k:cpu(v) for k,v in value.items()}
                    if isinstance(value,(tuple,list)):return [cpu(v) for v in value]
                    return value
                prediction=cpu(prediction)
                assert len(prediction)==1 and 'pts_bbox' in prediction[0]
                torch.save(prediction,str(folder/'prediction.pt'))
                write(state_path,dict(status='COMPLETE',actual_model_calls=1,token=token,
                                     prediction_sha256=sha(folder/'prediction.pt')))
            except BaseException as error:
                write(state_path,dict(status='FAILED',actual_model_calls=1,token=token,error=str(error)))
                raise
        predictions.extend(prediction)
        boxes=data['gt_bboxes_3d'].data[0][0];labels=data['gt_labels_3d'].data[0][0]
        write(reference/'results/map/gt'/(token+'.json'),dict(bboxes=[b.tolist() for b in boxes.fixed_num_sampled_points],labels=labels.tolist()))
        print(json.dumps(dict(phase='CLEAN_ACQUISITION',frames=len(predictions),actual_calls=len(predictions))),flush=True)
        if args.probe_only:
            from attack_toolkit.src.search.rsa_connectivity import boundary_obstacles
            box=prediction[0]['pts_bbox']
            obstacles=boundary_obstacles(box['pts_3d'].numpy(),box['scores_3d'].numpy(),box['labels_3d'].numpy())
            assert len(obstacles)>0
            write(work/'logs/real_model_probe.json',dict(status='PASS',token=token,
                actual_model_calls=1,charge='call 1 of this frame; reused during full search',
                obstacle_points=len(obstacles),image_shape=list(data['img'][0].data[0].shape),
                cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                checkpoint_sha256=identity['checkpoint_sha256']))
            return
    dataset.format_results(predictions,jsonfile_prefix=str(reference/'results/map/clean'))
    write(reference/'acquisition_complete.json',dict(frames=100,actual_calls=100,charge='first call of each 400-call search'))


if __name__=='__main__':main()
