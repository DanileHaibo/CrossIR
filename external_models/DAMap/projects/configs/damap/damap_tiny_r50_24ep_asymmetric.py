"""DAMap R50/24ep evaluated on the shared asymmetric 100-scene subset."""

_base_ = ['./damap_tiny_r50_24ep.py']

asymmetric_ann_file = 'dataset/nuscenes_map_infos_temporal_val_asymmetric.pkl'
asymmetric_map_ann_file = 'dataset/nuscenes_map_anns_val_asymmetric.json'

data = dict(
    workers_per_gpu=4,
    val=dict(
        ann_file=asymmetric_ann_file,
        map_ann_file=asymmetric_map_ann_file,
        samples_per_gpu=1,
    ),
    test=dict(
        ann_file=asymmetric_ann_file,
        map_ann_file=asymmetric_map_ann_file,
        samples_per_gpu=1,
    ),
)
