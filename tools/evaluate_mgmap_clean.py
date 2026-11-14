#!/usr/bin/env python3
"""Evaluate cached MGMap clean maps with zero model calls and no map overwrite."""
import hashlib
import json
from pathlib import Path
import sys
import time

MAIN=Path('/root/MultiAngleBlind')
WORK=Path('/root/MGMap-setup')
SOURCE=WORK/'source'
GKT=SOURCE/'projects/mmdet3d_plugin/mgmap/modules/ops/geometric_kernel_attn'
sys.path[:0]=[str(GKT),str(SOURCE),str(MAIN)]


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    import torch
    from mmcv import Config
    import projects.mmdet3d_plugin
    from mmdet3d.datasets import build_dataset
    reference=WORK/'clean_reference'
    while not (reference/'acquisition_complete.json').exists():
        status=json.loads((WORK/'logs/campaign_status.json').read_text())
        if status['phase']=='FAILED':raise RuntimeError('Clean preparation failed')
        time.sleep(5)
    cfg=Config.fromfile(str(SOURCE/'projects/configs/mgmap/mgmap_cam_r50_30e.py'))
    cfg.data.test.ann_file=str(MAIN/'dataset/nuscenes_infos_temporal_val_maptr_asymmetric.pkl')
    cfg.data.test.map_ann_file=str(MAIN/'dataset/nuscenes_map_anns_val_asymmetric.json')
    cfg.data.test.data_root=str(MAIN/'data/nuscenes')
    cfg.data.test.test_mode=True;cfg.data.test.pop('samples_per_gpu',None)
    dataset=build_dataset(cfg.data.test)
    tokens=[i['token'] for i in dataset.data_infos]
    assert tokens==json.loads((reference/'search_manifest.json').read_text())['tokens'] and len(tokens)==100
    predictions=[]
    for token in tokens:
        folder=reference/'acquisition'/token
        state=json.loads((folder/'state.json').read_text())
        assert state['status']=='COMPLETE' and state['actual_model_calls']==1
        assert sha(folder/'prediction.pt')==state['prediction_sha256']
        predictions.extend(torch.load(str(folder/'prediction.pt'),map_location='cpu'))
    prefix=reference/'clean_metrics/export'
    metrics=dataset.evaluate(predictions,metric=['chamfer'],jsonfile_prefix=str(prefix))
    original=reference/'results/map/clean/pts_bbox/nuscmap_results.json'
    assert json.loads(original.read_text())['results']==json.loads((prefix/'pts_bbox/nuscmap_results.json').read_text())['results']
    path=reference/'results/map/clean/mAPs.json'
    assert not path.exists(),'Do not overwrite measured baseline metrics'
    path.write_text(json.dumps(metrics,indent=2))
    (reference/'clean_metrics/provenance.json').write_text(json.dumps(dict(new_model_calls=0,frames=100,
        clean_map_sha256=sha(original),metrics=metrics),indent=2))
    print(json.dumps(metrics),flush=True)


if __name__=='__main__':main()
