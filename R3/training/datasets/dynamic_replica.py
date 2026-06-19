import os
import os.path as osp
import pickle

import numpy as np
from tqdm import tqdm

from R3.training.datasets.base.base_multiview_dataset import BaseMultiViewDataset
from R3.training.datasets.cache_utils import cache_path_for
from R3.training.utils.image import imread_cv2


class DynamicReplica(BaseMultiViewDataset):
    def __init__(self, *args, ROOT, **kwargs):
        self.ROOT = ROOT
        self.video = True
        self.is_metric = True
        self.max_interval = 16
        super().__init__(*args, **kwargs)

        self.loaded_data = self._load_data(self.split)

    def _load_data(self, split):
        """Load scene metadata, with pickle caching for fast restarts."""
        cache_path = cache_path_for(self.ROOT, f"pre-calculated-loaddata-{self.num_views}.pkl")

        if os.path.exists(cache_path):
            with open(cache_path, "rb") as f:
                pre_calculated_data = pickle.load(f)

                self.scenes = pre_calculated_data["scenes"]
                self.sceneids = pre_calculated_data["sceneids"]
                self.images = pre_calculated_data["images"]
                self.start_img_ids = pre_calculated_data["start_img_ids"]
                self.scene_img_list = pre_calculated_data["scene_img_list"]

            return

        self.scenes = os.listdir(os.path.join(self.ROOT, split))

        offset = 0
        scenes = []
        sceneids = []
        scene_img_list = []
        images = []
        start_img_ids = []

        j = 0
        for scene in tqdm(self.scenes, desc="DynamicReplica"):
            scene_dir = osp.join(self.ROOT, self.split, scene, "left")
            if not os.path.isdir(scene_dir):
                continue
            rgb_dir = osp.join(scene_dir, "rgb")
            basenames = sorted(
                [f[:-4] for f in os.listdir(rgb_dir) if f.endswith(".png")],
                key=lambda x: float(x),
            )
            num_imgs = len(basenames)
            img_ids = list(np.arange(num_imgs) + offset)
            cut_off = self.cut_off
            if num_imgs < cut_off:
                print(f"Skipping {scene}")
                continue

            start_img_ids_ = img_ids[: num_imgs - cut_off + 1]
            start_img_ids.extend(start_img_ids_)
            sceneids.extend([j] * num_imgs)
            images.extend(basenames)
            scenes.append(scene)
            scene_img_list.append(img_ids)

            offset += num_imgs
            j += 1

        self.scenes = scenes
        self.sceneids = sceneids
        self.images = images
        self.start_img_ids = start_img_ids
        self.scene_img_list = scene_img_list

        with open(cache_path, "wb") as f:
            pickle.dump(
                dict(
                    scenes=self.scenes,
                    sceneids=self.sceneids,
                    images=images,
                    start_img_ids=start_img_ids,
                    scene_img_list=scene_img_list,
                ),
                f,
            )

    def __len__(self):
        return len(self.start_img_ids)

    def get_image_num(self):
        """Return total number of images across all scenes."""
        return len(self.images)

    def _get_views(self, idx, resolution, rng, num_views):
        """Sample a contiguous video clip and return per-frame view dicts."""
        start_id = self.start_img_ids[idx]
        all_image_ids = self.scene_img_list[self.sceneids[start_id]]
        pos, ordered_video = self.get_seq_from_start_id(
            num_views,
            start_id,
            all_image_ids,
            rng,
            max_interval=self.max_interval,
            video_prob=1.0,
            fix_interval_prob=1.0,
        )
        image_idxs = np.array(all_image_ids)[pos]

        views = []
        for v, view_idx in enumerate(image_idxs):
            scene_id = self.sceneids[view_idx]
            scene_dir = osp.join(self.ROOT, self.split, self.scenes[scene_id], "left")
            rgb_dir = osp.join(scene_dir, "rgb")
            depth_dir = osp.join(scene_dir, "depth")
            cam_dir = osp.join(scene_dir, "cam")

            basename = self.images[view_idx]

            # Load RGB image
            rgb_image = imread_cv2(osp.join(rgb_dir, basename + ".png"))
            # Load depthmap
            depthmap = np.load(osp.join(depth_dir, basename + ".npy"))
            depthmap[~np.isfinite(depthmap)] = 0  # invalid

            cam = np.load(osp.join(cam_dir, basename + ".npz"))
            # Processed DynamicReplica camera files already store OpenCV cam-to-world poses,
            # matching BaseMultiViewDataset and OmniWorldGame.
            camera_pose = cam["pose"]
            intrinsics = cam["intrinsics"]

            rgb_image, depthmap, intrinsics = self._crop_resize_if_necessary(
                rgb_image, depthmap, intrinsics, resolution, rng=rng, info=view_idx
            )

            # generate img mask and raymap mask
            img_mask, ray_mask = self.get_img_and_ray_masks(self.is_metric, v, rng, p=[0.85, 0.10, 0.05])

            views.append(
                dict(
                    img=rgb_image,
                    depthmap=depthmap.astype(np.float32),
                    camera_pose=camera_pose.astype(np.float32),
                    camera_intrinsics=intrinsics.astype(np.float32),
                    dataset="dynamic_replica",
                    label=self.scenes[scene_id] + "_" + basename,
                    instance=f"{str(idx)}_{str(view_idx)}",
                    is_metric=self.is_metric,
                    is_video=ordered_video,
                    quantile=np.array(1.0, dtype=np.float32),
                    img_mask=img_mask,
                    ray_mask=ray_mask,
                    camera_only=False,
                    depth_only=False,
                    single_view=False,
                    reset=False,
                )
            )
        assert len(views) == num_views
        return views
