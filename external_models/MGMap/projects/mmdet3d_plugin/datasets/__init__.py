from .nuscenes_dataset import CustomNuScenesDataset
from .builder import custom_build_dataset

from .nuscenes_map_dataset import CustomNuScenesLocalMapDataset
# AV2 dataset requires Python 3.9+, delay import to avoid errors in Python 3.8
try:
    from .av2_map_dataset import CustomAV2LocalMapDataset
except (ImportError, TypeError) as e:
    if "Type subscription requires python >= 3.9" in str(e) or "No module named 'av2'" in str(e):
        CustomAV2LocalMapDataset = None
        import warnings
        warnings.warn(f"AV2 dataset not available: {e}. AV2 dataset requires Python 3.9+.")
    else:
        raise
__all__ = [
    'CustomNuScenesDataset','CustomNuScenesLocalMapDataset'
]
