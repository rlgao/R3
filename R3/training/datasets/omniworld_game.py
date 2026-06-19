import json
import os
import os.path as osp
import pickle

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm

from R3.training.datasets.base.base_multiview_dataset import (
    BaseMultiViewDataset,
)
from R3.training.datasets.cache_utils import cache_path_for
from R3.training.utils.image import imread_cv2


def load_split_info(scene_dir):
    """Load split metadata for one OmniWorld scene."""
    with open(osp.join(scene_dir, "split_info.json"), "r", encoding="utf-8") as file_obj:
        return json.load(file_obj)


def _filter_depth_by_quantile(depthmaps, quantile=0.98):
    """Suppress large positive depth outliers while preserving invalid and sky labels."""
    depthmaps = np.asarray(depthmaps, dtype=np.float32)
    squeeze_output = depthmaps.ndim == 2
    if squeeze_output:
        depthmaps = depthmaps[None, ...]

    filtered = depthmaps.copy()
    for idx in range(filtered.shape[0]):
        valid_positive = filtered[idx] > 0
        if not np.any(valid_positive):
            continue
        threshold = np.quantile(filtered[idx][valid_positive], quantile)
        filtered[idx][valid_positive & (filtered[idx] > threshold)] = 0.0

    if squeeze_output:
        return filtered[0]
    return filtered


def load_camera_poses(scene_dir, split_idx):
    """Load and validate split-local camera intrinsics and world-to-camera poses."""
    split_info = load_split_info(scene_dir)
    frame_indices = np.asarray(split_info["split"][split_idx], dtype=np.int32)

    cam_file = osp.join(scene_dir, "camera", f"split_{split_idx}.json")
    with open(cam_file, "r", encoding="utf-8") as file_obj:
        cam = json.load(file_obj)

    focals = np.asarray(cam["focals"], dtype=np.float32)
    quat_wxyz = np.asarray(cam["quats"], dtype=np.float32)
    translations = np.asarray(cam["trans"], dtype=np.float32)
    frame_count = len(frame_indices)
    if not (len(focals) == len(quat_wxyz) == len(translations) == frame_count):
        raise ValueError(f"Camera metadata length mismatch for {scene_dir} split {split_idx}")

    valid_mask = np.isfinite(focals)
    valid_mask &= np.isfinite(quat_wxyz).all(axis=1)
    valid_mask &= np.isfinite(translations).all(axis=1)

    invalid_frames = cam.get("invalid_frame", [])
    if invalid_frames:
        invalid_frames = np.asarray(invalid_frames, dtype=np.int32)
        invalid_local = invalid_frames[(invalid_frames >= 0) & (invalid_frames < frame_count)]
        if invalid_local.size > 0:
            valid_mask[invalid_local] = False
        valid_mask &= ~np.isin(frame_indices, invalid_frames)

    quat_xyzw = np.concatenate([quat_wxyz[:, 1:], quat_wxyz[:, :1]], axis=1)
    quat_norm = np.linalg.norm(quat_xyzw, axis=1)
    valid_mask &= quat_norm > 1e-8
    if not np.any(valid_mask):
        raise ValueError(f"No valid camera poses for {scene_dir} split {split_idx}")

    frame_indices = frame_indices[valid_mask]
    focals = focals[valid_mask]
    quat_xyzw = quat_xyzw[valid_mask] / quat_norm[valid_mask, None]
    translations = translations[valid_mask]

    intrinsics = np.repeat(np.eye(3, dtype=np.float32)[None, ...], len(frame_indices), axis=0)
    intrinsics[:, 0, 0] = focals
    intrinsics[:, 1, 1] = focals
    intrinsics[:, 0, 2] = np.float32(cam["cx"])
    intrinsics[:, 1, 2] = np.float32(cam["cy"])

    extrinsics = np.repeat(np.eye(4, dtype=np.float32)[None, ...], len(frame_indices), axis=0)
    extrinsics[:, :3, :3] = R.from_quat(quat_xyzw).as_matrix().astype(np.float32)
    extrinsics[:, :3, 3] = translations.astype(np.float32)
    return intrinsics, extrinsics, frame_indices


def load_depth(depth_path):
    """Decode OmniWorld inverse-depth PNGs into metric depth with explicit invalid labels."""
    depthmap = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    if depthmap is None:
        raise FileNotFoundError(depth_path)

    depthmap = depthmap.astype(np.float32) / 65535.0
    if depthmap.ndim == 3:
        depthmap = depthmap[:, :, 0]

    near_mask = depthmap < 0.0015
    far_mask = depthmap > (65500.0 / 65535.0)

    near, far = 1.0, 1000.0
    depthmap = depthmap / (far - depthmap * (far - near)) / 0.004
    depthmap[~np.isfinite(depthmap)] = 0.0

    valid_mask = ~(near_mask | far_mask)
    depthmap[~valid_mask] = 0.0
    depthmap[far_mask] = -1.0
    return depthmap.astype(np.float32)


class OmniWorldGame_Multi(BaseMultiViewDataset):
    def __init__(
        self,
        *args,
        ROOT,
        min_interval=2,
        max_interval=15,
        fixed_interval=None,
        max_scenes=None,
        **kwargs,
    ):
        self.ROOT = ROOT
        self.video = True
        self.is_metric = True
        self.min_interval = min_interval
        self.max_interval = max_interval
        self.fixed_interval = None if fixed_interval is None else int(fixed_interval)
        self.max_scenes = max_scenes
        if self.fixed_interval is not None and self.fixed_interval <= 0:
            raise ValueError(f"fixed_interval must be > 0, got {self.fixed_interval}")
        super().__init__(*args, **kwargs)
        self._load_data()

    def _get_cache_path(self):
        """Build a cache path that is stable for this loader configuration."""
        cache_name = (
            f"pre-calculated-loaddata-omniworld-v3-n{self.num_views}-min{self.min_interval}-max{self.max_interval}"
        )
        if self.fixed_interval is not None:
            cache_name += f"-fixed{self.fixed_interval}"
        if self.max_scenes is not None:
            cache_name += f"-maxscenes{self.max_scenes}"
        return cache_path_for(self.ROOT, cache_name + ".pkl")

    def _load_data(self):
        cache_path = self._get_cache_path()
        if osp.exists(cache_path):
            with open(cache_path, "rb") as file_obj:
                self.sequences = pickle.load(file_obj)
            return

        scene_names = sorted(
            scene_name for scene_name in os.listdir(self.ROOT) if osp.isdir(osp.join(self.ROOT, scene_name))
        )
        if self.max_scenes is not None:
            scene_names = scene_names[: self.max_scenes]

        min_required_interval = self.fixed_interval if self.fixed_interval is not None else self.min_interval
        required_len = 1 + (self.num_views - 1) * min_required_interval
        sequences = []

        for scene_name in tqdm(scene_names, desc="Loading OmniWorld_game"):
            scene_dir = osp.join(self.ROOT, scene_name)
            if not osp.isfile(osp.join(scene_dir, "split_info.json")):
                continue
            if not osp.isdir(osp.join(scene_dir, "color")):
                continue
            if not osp.isdir(osp.join(scene_dir, "depth")):
                continue
            if not osp.isdir(osp.join(scene_dir, "camera")):
                continue

            split_info = load_split_info(scene_dir)
            split_lists = split_info.get("split", [])
            if not split_lists:
                continue

            for split_idx, frame_indices in enumerate(split_lists):
                if len(frame_indices) < required_len:
                    continue

                cam_path = osp.join(scene_dir, "camera", f"split_{split_idx}.json")
                if not osp.isfile(cam_path):
                    continue

                try:
                    intrinsics, w2c, filtered_indices = load_camera_poses(scene_dir, split_idx)
                except (KeyError, OSError, ValueError, json.JSONDecodeError):
                    continue

                if len(filtered_indices) < required_len:
                    continue

                if self.fixed_interval is None:
                    feasible_intervals = [
                        interval
                        for interval in range(self.min_interval, self.max_interval + 1)
                        if 1 + (self.num_views - 1) * interval <= len(filtered_indices)
                    ]
                else:
                    feasible_intervals = (
                        [self.fixed_interval]
                        if 1 + (self.num_views - 1) * self.fixed_interval <= len(filtered_indices)
                        else []
                    )
                if not feasible_intervals:
                    continue

                sequences.append(
                    dict(
                        scene_name=scene_name,
                        scene_dir=scene_dir,
                        split_idx=split_idx,
                        frame_indices=filtered_indices.astype(np.int32),
                        intrinsics=intrinsics.astype(np.float32),
                        w2c=w2c.astype(np.float32),
                        feasible_intervals=np.asarray(feasible_intervals, dtype=np.int32),
                    )
                )

        self.sequences = sequences
        with open(cache_path, "wb") as file_obj:
            pickle.dump(sequences, file_obj)

    def __len__(self):
        return len(self.sequences)

    def get_stats(self):
        return f"{len(self.sequences)} sequences"

    def _sample_positions(self, seq_len, rng, num_views, feasible_intervals):
        interval = int(rng.choice(feasible_intervals))
        max_start = seq_len - 1 - interval * (num_views - 1)
        start_pos = int(rng.integers(0, max_start + 1))
        positions = [start_pos + interval * view_idx for view_idx in range(num_views)]
        return positions

    def _get_views(self, idx, resolution, rng, num_views):
        seq = self.sequences[idx]
        positions = self._sample_positions(
            len(seq["frame_indices"]),
            rng,
            num_views,
            seq["feasible_intervals"],
        )

        views = []
        for view_order, pos in enumerate(positions):
            frame_idx = int(seq["frame_indices"][pos])
            basename = f"{frame_idx:06d}"
            rgb_path = osp.join(seq["scene_dir"], "color", basename + ".png")
            depth_path = osp.join(seq["scene_dir"], "depth", basename + ".png")

            rgb_image = imread_cv2(rgb_path, cv2.IMREAD_COLOR)
            depthmap = load_depth(depth_path)
            intrinsics = seq["intrinsics"][pos].copy().astype(np.float32)
            camera_pose = np.linalg.inv(seq["w2c"][pos]).astype(np.float32)

            if not np.isfinite(intrinsics).all():
                raise ValueError(
                    f"Invalid intrinsics for {seq['scene_name']} split {seq['split_idx']} frame {basename}"
                )
            if not np.isfinite(camera_pose).all():
                raise ValueError(f"Invalid pose for {seq['scene_name']} split {seq['split_idx']} frame {basename}")

            rgb_image, depthmap, intrinsics = self._crop_resize_if_necessary(
                rgb_image,
                depthmap,
                intrinsics,
                resolution,
                rng=rng,
                info=f"{seq['scene_name']}/split_{seq['split_idx']}/{basename}",
            )
            depthmap = _filter_depth_by_quantile(depthmap, quantile=0.98)
            depthmap = np.nan_to_num(depthmap, nan=0.0, posinf=0.0, neginf=-1.0)

            img_mask, ray_mask = self.get_img_and_ray_masks(
                self.is_metric,
                view_order,
                rng,
                p=[0.9, 0.05, 0.05],
            )

            views.append(
                dict(
                    img=rgb_image,
                    depthmap=depthmap.astype(np.float32),
                    camera_pose=camera_pose,
                    camera_intrinsics=intrinsics.astype(np.float32),
                    dataset="OmniWorldGame",
                    label=f"{seq['scene_name']}_split{seq['split_idx']}_{basename}",
                    instance=rgb_path,
                    is_metric=self.is_metric,
                    is_video=True,
                    quantile=np.array(0.98, dtype=np.float32),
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
