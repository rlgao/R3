import argparse
import os
import os.path as osp
import pickle
import sys

import numpy as np

sys.path.append(osp.join(osp.dirname(__file__), "..", "..", ".."))
from tqdm import tqdm

from R3.training.datasets.base.base_multiview_dataset import BaseMultiViewDataset
from R3.training.datasets.cache_utils import cache_path_for
from R3.training.utils.image import imread_cv2


class KITTI360_Multi(BaseMultiViewDataset):
    def __init__(self, *args, ROOT, **kwargs):
        # KITTI-360 is a metric outdoor driving sequence dataset with rectified perspective images.
        self.ROOT = ROOT
        self.video = True
        self.is_metric = True
        self.min_interval = 2
        self.max_interval = 16
        super().__init__(*args, **kwargs)
        self.loaded_data = self._load_data()

    def _load_data(self):
        # Cache the per-frame index across scenes; mirrors the realestate10k pattern.
        cache_path = cache_path_for(
            self.ROOT,
            f"pre-calculated-loaddata-{self.num_views}-min{self.min_interval}-max{self.max_interval}-fixed.pkl",
        )
        if os.path.exists(cache_path):
            with open(cache_path, "rb") as f:
                pre_calculated_data = pickle.load(f)
                self.scenes = pre_calculated_data["scenes"]
                self.sceneids = pre_calculated_data["sceneids"]
                self.images = pre_calculated_data["images"]
                self.start_img_ids = pre_calculated_data["start_img_ids"]
                self.scene_img_list = pre_calculated_data["scene_img_list"]
            self.invalid_scenes = {scene: False for scene in self.scenes}
            return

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
            cam_dir = osp.join(scene_dir, "cam")
            if not osp.isdir(rgb_dir) or not osp.isdir(cam_dir):
                continue
            basenames = sorted(f[:-4] for f in os.listdir(rgb_dir) if f.endswith(".jpg"))
            # Restrict to frames that also have a pose npz; KITTI-360 poses are sparse vs raw frames.
            available_cams = {f[:-4] for f in os.listdir(cam_dir) if f.endswith(".npz")}
            basenames = [b for b in basenames if b in available_cams]

            num_imgs = len(basenames)
            cut_off = 1 + self.min_interval * (self.num_views - 1)
            if self.allow_repeat:
                cut_off = max(cut_off, max(self.num_views // 3, 3))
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
                ),
                f,
            )

        self.invalid_scenes = {scene: False for scene in self.scenes}

    def __len__(self):
        return len(self.start_img_ids)

    def get_image_num(self):
        # Total number of frames across all scenes; used by the dataset weighting logic.
        return len(self.images)

    def _sample_fixed_interval_sequence(self, start_id, all_image_ids, rng, num_views):
        # Sample an ordered sequence with one shared stride across all frame gaps.
        pos_ref = all_image_ids.index(start_id)
        if num_views == 1:
            return [pos_ref], True

        remaining = len(all_image_ids) - 1 - pos_ref
        max_valid_interval = min(self.max_interval, remaining // (num_views - 1))
        if max_valid_interval < self.min_interval:
            raise ValueError(
                f"Not enough frames after start_id={start_id} to sample {num_views} views with min_interval={self.min_interval}"
            )

        fixed_interval = int(rng.integers(self.min_interval, max_valid_interval + 1))
        pos = [pos_ref + step * fixed_interval for step in range(num_views)]
        return pos, True

    def _get_views(self, idx, resolution, rng, num_views):
        # Sample a fixed-stride window of frames from the chosen scene.
        invalid_seq = True
        scene, start_id = self.start_img_ids[idx]

        while invalid_seq:
            while self.invalid_scenes[scene]:
                idx = rng.integers(low=0, high=len(self.start_img_ids))
                scene, start_id = self.start_img_ids[idx]

            all_image_ids = self.scene_img_list[self.sceneids[start_id]]
            try:
                pos, ordered_video = self._sample_fixed_interval_sequence(start_id, all_image_ids, rng, num_views)
            except ValueError:
                idx = rng.integers(low=0, high=len(self.start_img_ids))
                scene, start_id = self.start_img_ids[idx]
                continue
            image_idxs = np.array(all_image_ids)[pos]

            views = []
            for view_idx in image_idxs:
                scene_id = self.sceneids[view_idx]
                scene_dir = osp.join(self.ROOT, self.scenes[scene_id])
                rgb_dir = osp.join(scene_dir, "rgb")
                cam_dir = osp.join(scene_dir, "cam")
                depth_dir = osp.join(scene_dir, "depth")

                basename = self.images[view_idx]
                depth_path = osp.join(depth_dir, basename + ".npy")
                has_depth = osp.exists(depth_path)

                try:
                    rgb_image = imread_cv2(osp.join(rgb_dir, basename + ".jpg"))
                    if has_depth:
                        # Sparse depth rendered from the KITTI-360 fused point cloud (meters, 0=invalid).
                        depthmap = np.load(depth_path).astype(np.float32)
                        depthmap[~np.isfinite(depthmap)] = 0.0
                    else:
                        # Placeholder consumed only when camera_only=True (still indicates RGB-only scene).
                        depthmap = np.ones_like(rgb_image[..., 0], dtype=np.float32)
                    cam = np.load(osp.join(cam_dir, basename + ".npz"))
                    intrinsics = cam["intrinsics"]
                    camera_pose = cam["pose"]
                except Exception:
                    print(f"Error loading {scene} {basename}, marking scene invalid")
                    self.invalid_scenes[scene] = True
                    break

                rgb_image, depthmap, intrinsics = self._crop_resize_if_necessary(
                    rgb_image, depthmap, intrinsics, resolution, rng=rng, info=view_idx
                )

                views.append(
                    dict(
                        img=rgb_image,
                        depthmap=depthmap.astype(np.float32),
                        camera_pose=camera_pose.astype(np.float32),
                        camera_intrinsics=intrinsics.astype(np.float32),
                        dataset="KITTI360",
                        label=self.scenes[scene_id] + "_" + basename,
                        instance=f"{str(idx)}_{str(view_idx)}",
                        is_metric=self.is_metric,
                        is_video=ordered_video,
                        quantile=np.array(0.98, dtype=np.float32),
                        img_mask=True,
                        ray_mask=False,
                        camera_only=not has_depth,
                        depth_only=False,
                        single_view=False,
                        reset=False,
                    )
                )
            if len(views) == num_views:
                invalid_seq = False
        return views


def save_debug_sample_pointcloud(dataset, output_dir, sample_idx=0):
    # Export one sampled KITTI-360 sequence as a colored point cloud for inspection.
    import trimesh

    os.makedirs(output_dir, exist_ok=True)

    views = dataset[(sample_idx, 0)]
    all_points = []
    all_colors = []
    for view in views:
        image = np.array(view["img"]).transpose(1, 2, 0)
        image = np.clip((image + 1.0) / 2.0, 0.0, 1.0)
        valid_mask = np.asarray(view["valid_mask"], dtype=bool)
        points = np.asarray(view["pts3d"], dtype=np.float32)[valid_mask]
        colors = (image[valid_mask] * 255).astype(np.uint8)
        if points.size == 0:
            continue
        all_points.append(points)
        all_colors.append(colors)

    if not all_points:
        raise RuntimeError("No valid points were produced for the debug KITTI-360 sample")

    sample_cloud = trimesh.PointCloud(np.concatenate(all_points, axis=0), colors=np.concatenate(all_colors, axis=0))
    sample_path = osp.join(output_dir, f"kitti360_sample_{sample_idx}.ply")
    sample_cloud.export(sample_path)
    print(f"Saved debug point cloud to {sample_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export a debug KITTI-360 sample point cloud")
    parser.add_argument("--root", required=True, help="Path to the preprocessed KITTI-360 dataset root")
    parser.add_argument("--output-dir", default="tmp", help="Directory for debug artifacts")
    parser.add_argument("--sample-idx", type=int, default=0, help="Dataset sample index to export")
    parser.add_argument("--num-views", type=int, default=8, help="Number of views in the sampled window")
    parser.add_argument("--resolution", type=int, default=224, help="Square output resolution for the sample")
    parser.add_argument("--split", default=None, help="Optional split passed to the dataset")
    parser.add_argument("--seed", type=int, default=0, help="Dataset RNG seed for reproducible sampling")
    args = parser.parse_args()

    dataset = KITTI360_Multi(
        ROOT=args.root,
        split=args.split,
        resolution=(args.resolution, args.resolution),
        num_views=args.num_views,
        seed=args.seed,
    )
    save_debug_sample_pointcloud(dataset, args.output_dir, sample_idx=args.sample_idx)
