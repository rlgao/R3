import os.path as osp
import pickle
import json
import os
import sys
import itertools

sys.path.append(osp.join(osp.dirname(__file__), "..", ".."))
import cv2
import numpy as np

from R3.training.datasets.base.base_multiview_dataset import (
    BaseMultiViewDataset,
)
from R3.training.utils.image import imread_cv2

from safetensors.numpy import save_file, load_file

broken_scenes = [
    "ai_003_001",
    "ai_004_009",
    "ai_015_006",
    "ai_038_007",
    "ai_046_001",
    "ai_046_009",
    "ai_048_004",
    "ai_053_005",
    "ai_012_007",
    "ai_013_001",
    "ai_023_008",
    "ai_026_020",
    "ai_023_009",
    "ai_038_007",
    "ai_023_004",
    "ai_023_006",
    "ai_026_013",
    "ai_026_018",
]


class HyperSim_Multi(BaseMultiViewDataset):

    def __init__(self, *args, split, ROOT, **kwargs):
        self.ROOT = ROOT
        self.video = True
        self.is_metric = True
        self.max_interval = 4
        # if debug_mode, only use the first scene
        self.debug_mode = kwargs.pop("debug_mode", False)
        if self.debug_mode:
            print("HyperSim_Multi debug_mode is on!")
        super().__init__(*args, **kwargs)

        self.loaded_data = self._load_data()
        # https://github.com/apple/ml-hypersim/issues/22

    def _load_data(self):

        if os.path.exists(
            osp.join(self.ROOT, f"pre-calculated-loaddata-{self.num_views}.pkl")
        ):
            with open(
                osp.join(self.ROOT, f"pre-calculated-loaddata-{self.num_views}.pkl"),
                "rb",
            ) as f:
                pre_calculated_data = pickle.load(f)

                self.scenes = pre_calculated_data["scenes"]
                self.sceneids = pre_calculated_data["sceneids"]
                self.images = pre_calculated_data["images"]
                self.start_img_ids = pre_calculated_data["start_img_ids"]
                self.scene_img_list = pre_calculated_data["scene_img_list"]

        else:

            self.all_scenes = sorted(
                [
                    f
                    for f in os.listdir(self.ROOT)
                    if os.path.isdir(osp.join(self.ROOT, f))
                ]
            )
            if self.debug_mode:
                # print(
                #     f"Debug Mode: Limiting dataset to the first scene: {subscenes[0]}"
                # )
                self.all_scenes = [self.all_scenes[5]]
            subscenes = []
            for scene in self.all_scenes:
                if scene in broken_scenes:
                    print("hypersim ignore: ", scene)
                    continue
                # not empty
                subscenes.extend(
                    [
                        osp.join(scene, f)
                        for f in os.listdir(osp.join(self.ROOT, scene))
                        if os.path.isdir(osp.join(self.ROOT, scene, f))
                        and len(os.listdir(osp.join(self.ROOT, scene, f))) > 0
                    ]
                )

                # exit(0)

            offset = 0
            scenes = []
            sceneids = []
            images = []
            start_img_ids = []
            scene_img_list = []
            j = 0
            for scene_idx, scene in enumerate(subscenes):
                scene_dir = osp.join(self.ROOT, scene)
                if not os.path.isdir(scene_dir):
                    continue
                rgb_paths = sorted(
                    [f for f in os.listdir(scene_dir) if f.endswith(".png")]
                )
                assert len(rgb_paths) > 0, f"{scene_dir} is empty."
                num_imgs = len(rgb_paths)
                cut_off = self.cut_off
                if num_imgs < cut_off:
                    print(f"Skipping {scene}")
                    continue
                img_ids = list(np.arange(num_imgs) + offset)
                start_img_ids_ = img_ids[: num_imgs - cut_off + 1]

                scenes.append(scene)
                scene_img_list.append(img_ids)
                sceneids.extend([j] * num_imgs)
                images.extend(rgb_paths)
                start_img_ids.extend(start_img_ids_)
                offset += num_imgs
                j += 1

            self.scenes = scenes
            self.sceneids = sceneids
            self.images = images
            self.scene_img_list = scene_img_list
            self.start_img_ids = start_img_ids

            with open(
                osp.join(self.ROOT, f"pre-calculated-loaddata-{self.num_views}.pkl"),
                "wb",
            ) as f:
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
        return len(self.start_img_ids) * 10

    def get_image_num(self):
        return len(self.images)

    def _get_views(self, idx, resolution, rng, num_views):
        idx = idx // 10
        start_id = self.start_img_ids[idx]
        scene_id = self.sceneids[start_id]
        all_image_ids = self.scene_img_list[scene_id]
        pos, ordered_video = self.get_seq_from_start_id(
            num_views,
            start_id,
            all_image_ids,
            rng,
            max_interval=self.max_interval,
            block_shuffle=16,
        )
        image_idxs = np.array(all_image_ids)[pos]
        views = []
        for v, view_idx in enumerate(image_idxs):
            scene_id = self.sceneids[view_idx]
            scene_dir = osp.join(self.ROOT, self.scenes[scene_id])

            rgb_path = self.images[view_idx]
            depth_path = rgb_path.replace("rgb.png", "depth.npy")
            # cam_path = rgb_path.replace("rgb.png", "cam.safetensor")
            cam_path = rgb_path.replace("rgb.png", "cam.npz")

            rgb_image = imread_cv2(osp.join(scene_dir, rgb_path), cv2.IMREAD_COLOR)
            depthmap = np.load(osp.join(scene_dir, depth_path)).astype(np.float32)
            depthmap[~np.isfinite(depthmap)] = 0  # invalid
            # cam_file = load_file(osp.join(scene_dir, cam_path))
            cam_file = np.load(osp.join(scene_dir, cam_path))
            intrinsics = cam_file["intrinsics"].astype(np.float32)
            camera_pose = cam_file["pose"].astype(np.float32)

            rgb_image, depthmap, intrinsics = self._crop_resize_if_necessary(
                rgb_image, depthmap, intrinsics, resolution, rng=rng, info=view_idx
            )

            # generate img mask and raymap mask
            img_mask, ray_mask = self.get_img_and_ray_masks(
                self.is_metric, v, rng, p=[0.75, 0.2, 0.05]
            )

            views.append(
                dict(
                    img=rgb_image,
                    depthmap=depthmap.astype(np.float32),
                    camera_pose=camera_pose.astype(np.float32),
                    camera_intrinsics=intrinsics.astype(np.float32),
                    dataset="hypersim",
                    label=self.scenes[scene_id] + "_" + rgb_path,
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


if __name__ == "__main__":
    import trimesh

    num_views = 4
    dataset = HyperSim_Multi(
        split="train",
        ROOT="/path/to/cut3r_data/hypersim_processed",
        resolution=(224, 224),
        num_views=num_views,
    )
    save_dir = "visualization/hypersim_views"
    os.makedirs(save_dir, exist_ok=True)

    for idx in np.random.permutation(len(dataset))[:10]:
        os.makedirs(osp.join(save_dir, str(idx)), exist_ok=True)
        views = dataset[(idx, 0)]
        assert len(views) == num_views
        all_pts = []
        all_color = []
        for i, view in enumerate(views):
            img = np.array(view["img"]).transpose(1, 2, 0)
            save_path = osp.join(
                save_dir, str(idx), f"{i}_{view['label'].replace('/', '_')}.jpg"
            )
            img = img[..., ::-1]
            img = (img + 1) / 2
            cv2.imwrite(save_path, (img * 255).astype(np.uint8))
            print(f"save to {save_path}")
            img = img[..., ::-1]
            if "pts3d" in view:
                pts3d = np.array(view["pts3d"]).reshape(-1, 3)
                pct = trimesh.PointCloud(pts3d, colors=img.reshape(-1, 3))
                pct.export(save_path.replace(".jpg", ".ply"))
                all_pts.append(pts3d)
                all_color.append(img.reshape(-1, 3))

        if len(all_pts) > 0:
            all_pts = np.concatenate(all_pts, axis=0)
            all_color = np.concatenate(all_color, axis=0)
            pct = trimesh.PointCloud(all_pts, all_color)
            pct.export(osp.join(save_dir, str(idx), f"all.ply"))
