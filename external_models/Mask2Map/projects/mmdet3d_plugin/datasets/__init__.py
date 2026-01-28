from .nuscenes_dataset import CustomNuScenesDataset
from .builder import custom_build_dataset

from .nuscenes_map_dataset import CustomNuScenesLocalMapDataset
from .nuscenes_offlinemap_dataset import CustomNuScenesOfflineLocalMapDataset

# Lazy import for AV2 datasets to avoid requiring av2 package when only using nuScenes
try:
    from .av2_map_dataset import CustomAV2LocalMapDataset
    from .av2_offlinemap_dataset import CustomAV2OfflineLocalMapDataset
except ImportError:
    # av2 package not installed, skip AV2 dataset imports
    CustomAV2LocalMapDataset = None
    CustomAV2OfflineLocalMapDataset = None

__all__ = [
    'CustomNuScenesDataset','CustomNuScenesLocalMapDataset'
]
