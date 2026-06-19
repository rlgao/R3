import os
import os.path as osp
import pickle
import sys

import numpy as np

sys.path.append(osp.join(osp.dirname(__file__), "..", ".."))
from tqdm import tqdm

from R3.training.datasets.base.base_multiview_dataset import BaseMultiViewDataset
from R3.training.datasets.cache_utils import cache_path_for
from R3.training.utils.image import imread_cv2


class TartanGround_Multi(BaseMultiViewDataset):
    def __init__(self, *args, ROOT, **kwargs):
        # TartanGround is a metric simulated ground-robot dataset; depth is dense float32 meters.
        self.ROOT = ROOT
        self.video = True
        self.is_metric = True
        self.max_interval = 5
        super().__init__(*args, **kwargs)
        self.loaded_data = self._load_data()

    def _get_cache_signature(self):
        signature = []
        for scene in sorted(os.listdir(self.ROOT)):
            scene_dir = osp.join(self.ROOT, scene)
            if not osp.isdir(scene_dir):
                continue
            mtimes = [osp.getmtime(scene_dir)]
            for subdir in ("rgb", "depth", "cam"):
                subdir_path = osp.join(scene_dir, subdir)
                if osp.isdir(subdir_path):
                    mtimes.append(osp.getmtime(subdir_path))
                else:
                    mtimes.append(None)
            signature.append((scene, tuple(mtimes)))
        return signature

    def _load_data(self):
        # Cache the per-frame index across scenes; mirrors the kitti360 / mvs_synth pattern.
        cache_path = cache_path_for(self.ROOT, f"pre-calculated-loaddata-{self.num_views}.pkl")
        cache_signature = self._get_cache_signature()
        if os.path.exists(cache_path):
            with open(cache_path, "rb") as f:
                pre_calculated_data = pickle.load(f)
            if pre_calculated_data.get("cache_signature") == cache_signature:
                self.scenes = pre_calculated_data["scenes"]
                self.sceneids = pre_calculated_data["sceneids"]
                self.images = pre_calculated_data["images"]
                self.start_img_ids = pre_calculated_data["start_img_ids"]
                self.scene_img_list = pre_calculated_data["scene_img_list"]
                self.invalid_scenes = {scene: False for scene in self.scenes}
                return
            print(f"Rebuilding stale TartanGround cache: {cache_path}")

        all_scenes = sorted(os.listdir(self.ROOT))

        offset = 0
        scenes = []
        sceneids = []
        scene_img_list = []
        images = []
        start_img_ids = []

        j = 0
        for scene in tqdm(all_scenes):
            scene_dir = osp.join(self.ROOT, scene)
            if not osp.isdir(scene_dir):
                continue
            rgb_dir = osp.join(scene_dir, "rgb")
            depth_dir = osp.join(scene_dir, "depth")
            cam_dir = osp.join(scene_dir, "cam")
            if not (osp.isdir(rgb_dir) and osp.isdir(depth_dir) and osp.isdir(cam_dir)):
                continue
            basenames = sorted(f[:-4] for f in os.listdir(rgb_dir) if f.endswith(".jpg"))
            available_depth = {f[:-4] for f in os.listdir(depth_dir) if f.endswith(".npy")}
            available_cams = {f[:-4] for f in os.listdir(cam_dir) if f.endswith(".npz")}
            basenames = [b for b in basenames if b in available_depth and b in available_cams]

            num_imgs = len(basenames)
            cut_off = self.num_views if not self.allow_repeat else max(self.num_views // 3, 3)
            if num_imgs < cut_off:
                print(f"Skipping {scene}: only {num_imgs} frames (need {cut_off})")
                continue

            img_ids = list(np.arange(num_imgs) + offset)
            start_img_ids_ = img_ids[: num_imgs - cut_off + 1]

            start_img_ids.extend([(scene, idx) for idx in start_img_ids_])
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
                    cache_signature=cache_signature,
                ),
                f,
            )

        self.invalid_scenes = {scene: False for scene in self.scenes}

    def __len__(self):
        return len(self.start_img_ids)

    def get_image_num(self):
        # Total number of frames across all scenes; used by the dataset weighting logic.
        return len(self.images)

    def _get_views(self, idx, resolution, rng, num_views):
        # Sample a contiguous-or-strided window of frames from the chosen scene.
        invalid_seq = True
        scene, start_id = self.start_img_ids[idx]

        while invalid_seq:
            while self.invalid_scenes[scene]:
                idx = rng.integers(low=0, high=len(self.start_img_ids))
                scene, start_id = self.start_img_ids[idx]

            all_image_ids = self.scene_img_list[self.sceneids[start_id]]
            pos, ordered_video = self.get_seq_from_start_id(
                num_views, start_id, all_image_ids, rng, max_interval=self.max_interval
            )
            image_idxs = np.array(all_image_ids)[pos]

            views = []
            for v, view_idx in enumerate(image_idxs):
                scene_id = self.sceneids[view_idx]
                scene_dir = osp.join(self.ROOT, self.scenes[scene_id])
                rgb_dir = osp.join(scene_dir, "rgb")
                depth_dir = osp.join(scene_dir, "depth")
                cam_dir = osp.join(scene_dir, "cam")

                basename = self.images[view_idx]

                try:
                    rgb_image = imread_cv2(osp.join(rgb_dir, basename + ".jpg"))
                    depthmap = np.load(osp.join(depth_dir, basename + ".npy"))
                    cam = np.load(osp.join(cam_dir, basename + ".npz"))
                    intrinsics = cam["intrinsics"]
                    camera_pose = cam["pose"]
                except Exception:
                    print(f"Error loading {scene} {basename}, marking scene invalid")
                    self.invalid_scenes[scene] = True
                    break

                # Sky / invalid pixels: TartanAir simulator returns very large values (>1000m) for sky.
                depthmap = np.nan_to_num(depthmap, nan=0.0, posinf=0.0, neginf=0.0)
                depthmap[depthmap > 1000.0] = 0.0
                if depthmap[depthmap > 0].size > 0:
                    threshold = np.percentile(depthmap[depthmap > 0], 98)
                    depthmap[depthmap > threshold] = 0.0

                rgb_image, depthmap, intrinsics = self._crop_resize_if_necessary(
                    rgb_image, depthmap, intrinsics, resolution, rng=rng, info=view_idx
                )

                img_mask, ray_mask = self.get_img_and_ray_masks(self.is_metric, v, rng, p=[0.8, 0.15, 0.05])

                views.append(
                    dict(
                        img=rgb_image,
                        depthmap=depthmap.astype(np.float32),
                        camera_pose=camera_pose.astype(np.float32),
                        camera_intrinsics=intrinsics.astype(np.float32),
                        dataset="TartanGround",
                        label=self.scenes[scene_id] + "_" + basename,
                        instance=f"{str(idx)}_{str(view_idx)}",
                        is_metric=self.is_metric,
                        is_video=ordered_video,
                        quantile=np.array(0.98, dtype=np.float32),
                        img_mask=img_mask,
                        ray_mask=ray_mask,
                        camera_only=False,
                        depth_only=False,
                        single_view=False,
                        reset=False,
                    )
                )
            if len(views) == num_views:
                invalid_seq = False
        return views
