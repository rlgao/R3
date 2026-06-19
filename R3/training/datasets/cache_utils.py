import os
import os.path as osp


def cache_path_for(root, filename):
    cache_root = os.environ.get("STREAM3R_DATASET_CACHE_ROOT")
    if not cache_root:
        return osp.join(root, filename)

    mirror = osp.abspath(root).lstrip(osp.sep)
    cache_dir = osp.join(cache_root, mirror)
    os.makedirs(cache_dir, exist_ok=True)
    return osp.join(cache_dir, filename)
