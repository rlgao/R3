import os.path as osp
import os
import cv2
import numpy as np
import math
import pickle
import sys  # noqa: E402

sys.path.append(osp.join(osp.dirname(__file__), "..", ".."))


# SLAM3R_DIR = osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__))))
# from slam3r.datasets.base.base_stereo_view_dataset import BaseStereoViewDataset
from R3.training.datasets.base.base_multiview_dataset import (
    BaseMultiViewDataset,
)
from R3.training.datasets.cache_utils import cache_path_for
from R3.training.utils.image import imread_cv2
class Aria_Seq(BaseMultiViewDataset):

    def __init__(
        self,
        ROOT="/path/to/cut3r_data/processed_ase_2k",
        scene_name=None,
        depth_is_distance=True,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.ROOT = ROOT
        self.is_metric = True
        self.depth_is_distance = depth_is_distance

        # Filter scenes
        self.scene_names = sorted(
            [s for s in os.listdir(self.ROOT) if s.isdigit()], key=lambda x: int(x)
        )

        total_scene_num = len(self.scene_names)
        if self.split == "train":
            self.scene_names = self.scene_names[: int(total_scene_num * 0.9)]
        elif self.split == "test":
            self.scene_names = self.scene_names[int(total_scene_num * 0.9) :]

        if scene_name is not None:
            self.scene_names = [
                str(s)
                for s in (scene_name if isinstance(scene_name, list) else [scene_name])
            ]

        self._load_data()
        print(self)

    def _load_data(self):
        split_tag = self.split or "all"
        cache_path = cache_path_for(self.ROOT, f"pre-calculated-loaddata-aria-{split_tag}.pkl")
        if os.path.exists(cache_path):
            with open(cache_path, "rb") as f:
                data = pickle.load(f)
                self.sceneids = data["sceneids"]
                self.images = data["images"]
                self.intrinsics = data["intrinsics"]
                self.scene_to_indices = data["scene_to_indices"]
            return
        self.sceneids = []
        self.images = []
        self.intrinsics = []
        self.scene_to_indices = {}

        num_count = 0
        for id, scene_name in enumerate(self.scene_names):
            scene_dir = os.path.join(self.ROOT, scene_name)
            image_names = sorted(os.listdir(os.path.join(scene_dir, "color")))
            intrinsic = np.loadtxt(
                os.path.join(scene_dir, "intrinsic", "intrinsic_color.txt")
            )[:3, :3]

            image_num = len(image_names)

            # Map scene to its global index range
            self.scene_to_indices[id] = list(range(num_count, num_count + image_num))

            self.intrinsics.append(intrinsic)
            self.images += image_names
            self.sceneids += [id] * image_num
            num_count += image_num

        self.intrinsics = np.stack(self.intrinsics, axis=0)

        with open(cache_path, "wb") as f:
            pickle.dump(
                dict(
                    sceneids=self.sceneids,
                    images=self.images,
                    intrinsics=self.intrinsics,
                    scene_to_indices=self.scene_to_indices,
                ),
                f,
            )

    def __len__(self):
        # Dataset length is now the total number of frames
        return len(self.images)

    def get_img_idxes(self, idx, rng, num_views):
        """
        Uses BaseMultiViewDataset.get_seq_from_start_id exclusively.
        idx: the reference starting image index.
        """
        scene_id = self.sceneids[idx]
        ids_all = self.scene_to_indices[scene_id]

        # Keep Aria clips temporally dense, especially for dynamic long-view sampling.
        pos, is_video = self.get_seq_from_start_id(
            num_views=num_views,
            id_ref=idx,
            ids_all=ids_all,
            rng=rng,
            min_interval=1,
            max_interval=2,
            video_prob=1.0,
            fix_interval_prob=0.5,
        )
        return pos

    @staticmethod
    def _distance_to_z_depth(depthmap, intrinsics):
        H, W = depthmap.shape
        fx, fy = intrinsics[0, 0], intrinsics[1, 1]
        cx, cy = intrinsics[0, 2], intrinsics[1, 2]

        u, v = np.meshgrid(np.arange(W), np.arange(H))
        x = (u - cx) / fx
        y = (v - cy) / fy
        denom = np.sqrt(x * x + y * y + 1.0)
        z = np.where(denom > 0, depthmap / denom, 0.0)
        return z.astype(np.float32)

    def _get_views(self, idx, resolution, rng, num_views):
        image_idxes = self.get_img_idxes(idx, rng, num_views)
        views = []
        for view_idx in image_idxes:
            scene_id = self.sceneids[view_idx]
            scene_dir = osp.join(self.ROOT, self.scene_names[scene_id])
            intrinsics = self.intrinsics[scene_id]
            basename = self.images[view_idx]

            # Load Pose
            camera_pose = np.loadtxt(
                osp.join(scene_dir, "pose", basename.replace(".jpg", ".txt"))
            )
            # Load RGB
            rgb_image = imread_cv2(osp.join(scene_dir, "color", basename))
            # Load Depth
            depthmap = imread_cv2(
                osp.join(scene_dir, "depth", basename.replace(".jpg", ".png")),
                cv2.IMREAD_UNCHANGED,
            )
            depthmap[~np.isfinite(depthmap)] = 0
            depthmap = depthmap.astype(np.float32) / 1000

            if self.depth_is_distance:
                depthmap = self._distance_to_z_depth(depthmap, intrinsics)
            depthmap[depthmap > 20] = 0

            rgb_image, depthmap, intrinsics = self._crop_resize_if_necessary(
                rgb_image, depthmap, intrinsics, resolution, rng=rng, info=view_idx
            )

            views.append(
                dict(
                    img=rgb_image,
                    depthmap=depthmap.astype(np.float32),
                    camera_pose=camera_pose.astype(np.float32),
                    camera_intrinsics=intrinsics.astype(np.float32),
                    dataset="Aria",
                    label=f"{self.scene_names[scene_id]}_{basename}",
                    instance=f"{idx}_{view_idx}",
                    is_metric=self.is_metric,
                    is_video=True,  # Flagged as video for the downstream model
                    quantile=np.array(1.0, dtype=np.float32),
                    img_mask=True,
                    ray_mask=False,
                    camera_only=False,
                    depth_only=False,
                    single_view=False,
                    reset=False,
                )
            )
        return views


# class Aria_Seq(BaseMultiViewDataset):

#     def __init__(
#         self,
#         ROOT="/path/to/cut3r_data/processed_ase_2k",
#         #  num_views=2,
#         scene_name=None,  # specify scene name(s) to load
#         sample_freq=1,  # stride of the frmaes inside the sliding window
#         start_freq=1,  # start frequency for the sliding window
#         filter=False,  # filter out the windows with abnormally large stride
#         depth_is_distance=True,  # True if depthmap stores radial distance
#         rand_sel=False,  # randomly select views from a window
#         winsize=0,  # window size to randomly select views
#         sel_num=0,  # number of combinations to randomly select from a window
#         *args,
#         **kwargs,
#     ):
#         super().__init__(*args, **kwargs)
#         self.ROOT = ROOT
#         self.sample_freq = sample_freq
#         self.start_freq = start_freq
#         # self.num_views = num_views
#         self.is_metric = True
#         self.depth_is_distance = depth_is_distance

#         self.rand_sel = rand_sel
#         if rand_sel:
#             assert winsize > 0 and sel_num > 0
#             comb_num = math.comb(winsize - 1, self.num_views - 2)
#             assert comb_num >= sel_num
#             self.winsize = winsize
#             self.sel_num = sel_num
#         else:
#             self.winsize = sample_freq * (self.num_views - 1)

#         self.scene_names = os.listdir(self.ROOT)
#         self.scene_names = [
#             int(scene_name) for scene_name in self.scene_names if scene_name.isdigit()
#         ]
#         self.scene_names = sorted(self.scene_names)
#         self.scene_names = [str(scene_name) for scene_name in self.scene_names]
#         total_scene_num = len(self.scene_names)

#         if self.split == "train":
#             # choose 90% of the data as training set
#             self.scene_names = self.scene_names[: int(total_scene_num * 0.9)]
#         elif self.split == "test":
#             self.scene_names = self.scene_names[int(total_scene_num * 0.9) :]
#         if scene_name is not None:
#             assert self.split is None
#             if isinstance(scene_name, list):
#                 self.scene_names = scene_name
#             else:
#                 if isinstance(scene_name, int):
#                     scene_name = str(scene_name)
#                 assert isinstance(scene_name, str)
#                 self.scene_names = [scene_name]

#         self._load_data(filter=filter)
#         print(self)

#     def filter_windows(self, sid, eid, image_names):
#         return False

#     def _load_data(self, filter=False):
#         self.sceneids = []
#         self.images = []
#         self.intrinsics = []  # scene_num*(3,3)
#         self.win_bid = []

#         num_count = 0
#         for id, scene_name in enumerate(self.scene_names):
#             scene_dir = os.path.join(self.ROOT, scene_name)
#             # print(id, scene_name)
#             image_names = os.listdir(os.path.join(scene_dir, "color"))
#             image_names = sorted(image_names)
#             intrinsic = np.loadtxt(
#                 os.path.join(scene_dir, "intrinsic", "intrinsic_color.txt")
#             )[:3, :3]
#             image_num = len(image_names)
#             # precompute the window indices
#             for i in range(0, image_num, self.start_freq):
#                 last_id = i + self.winsize
#                 if last_id >= image_num:
#                     break
#                 if filter and self.filter_windows(i, last_id, image_names):
#                     continue
#                 self.win_bid.append((num_count + i, num_count + last_id))

#             self.intrinsics.append(intrinsic)
#             self.images += image_names
#             self.sceneids += [
#                 id,
#             ] * image_num
#             num_count += image_num
#         # print(self.sceneids, self.scene_names)
#         self.intrinsics = np.stack(self.intrinsics, axis=0)
#         print(self.intrinsics.shape)
#         assert len(self.sceneids) == len(
#             self.images
#         ), f"{len(self.sceneids)}, {len(self.images)}"

#     def __len__(self):
#         if self.rand_sel:
#             return self.sel_num * len(self.win_bid)
#         return len(self.win_bid)

#     def get_img_idxes(self, idx, rng, num_views):
#         if self.rand_sel:
#             sid, eid = self.win_bid[idx // self.sel_num]
#             if idx % self.sel_num == 0:
#                 return np.linspace(sid, eid, num_views, endpoint=True, dtype=int)

#             if self.num_views == 2:
#                 return [sid, eid]
#             sel_ids = rng.choice(range(sid + 1, eid), num_views - 2, replace=False)
#             sel_ids.sort()
#             return [sid] + list(sel_ids) + [eid]
#         else:
#             sid, eid = self.win_bid[idx]
#             return [sid + i * self.sample_freq for i in range(num_views)]

#     @staticmethod
#     def _distance_to_z_depth(depthmap, intrinsics):
#         """Convert radial distance to z-depth in camera coordinates."""
#         H, W = depthmap.shape
#         fx = intrinsics[0, 0]
#         fy = intrinsics[1, 1]
#         cx = intrinsics[0, 2]
#         cy = intrinsics[1, 2]

#         u, v = np.meshgrid(np.arange(W), np.arange(H))
#         x = (u - cx) / fx
#         y = (v - cy) / fy
#         denom = np.sqrt(x * x + y * y + 1.0)
#         z = np.where(denom > 0, depthmap / denom, 0.0)
#         return z.astype(np.float32)

#     def _get_views(self, idx, resolution, rng, num_views):

#         image_idxes = self.get_img_idxes(idx, rng, num_views)
#         # print(image_idxes)
#         views = []
#         for view_idx in image_idxes:
#             scene_id = self.sceneids[view_idx]
#             scene_dir = osp.join(self.ROOT, self.scene_names[scene_id])

#             intrinsics = self.intrinsics[scene_id]
#             basename = self.images[view_idx]
#             camera_pose = np.loadtxt(
#                 osp.join(scene_dir, "pose", basename.replace(".jpg", ".txt"))
#             )
#             # Load RGB image
#             rgb_image = imread_cv2(osp.join(scene_dir, "color", basename))
#             # Load depthmap
#             depthmap = imread_cv2(
#                 osp.join(scene_dir, "depth", basename.replace(".jpg", ".png")),
#                 cv2.IMREAD_UNCHANGED,
#             )
#             depthmap[~np.isfinite(depthmap)] = 0  # invalid
#             depthmap = depthmap.astype(np.float32) / 1000
#             if self.depth_is_distance:
#                 depthmap = self._distance_to_z_depth(depthmap, intrinsics)
#             depthmap[depthmap > 20] = 0  # invalid

#             rgb_image, depthmap, intrinsics = self._crop_resize_if_necessary(
#                 rgb_image, depthmap, intrinsics, resolution, rng=rng, info=view_idx
#             )

#             views.append(
#                 dict(
#                     img=rgb_image,
#                     depthmap=depthmap.astype(np.float32),
#                     camera_pose=camera_pose.astype(np.float32),
#                     camera_intrinsics=intrinsics.astype(np.float32),
#                     dataset="Aria",
#                     label=self.scene_names[scene_id] + "_" + basename,
#                     instance=f"{str(idx)}_{str(view_idx)}",
#                     # other stuffs in cut3r
#                     is_metric=self.is_metric,
#                     is_video=False,
#                     quantile=np.array(1.0, dtype=np.float32),
#                     img_mask=True,
#                     ray_mask=False,
#                     camera_only=False,
#                     depth_only=False,
#                     single_view=False,
#                     reset=False,
#                 )
#             )
#         # print([view['label'] for view in views])
#         return views


if __name__ == "__main__":
    import trimesh

    num_views = 8
    # dataset = Aria_Seq(resolution=(224,224),
    #                              num_views=num_views,
    #                              start_freq=1, sample_freq=2)
    dataset = Aria_Seq(
        split="train",
        resolution=(224, 224),
        num_views=num_views,
        start_freq=1,
        rand_sel=True,
        winsize=16,
        sel_num=3,
    )
    save_dir = "visualization/aria_seq_views"
    os.makedirs(save_dir, exist_ok=True)

    for idx in np.random.permutation(len(dataset))[:10]:
        os.makedirs(osp.join(save_dir, str(idx)), exist_ok=True)
        views = dataset[(idx, 0)]
        assert len(views) == num_views
        all_pts = []
        all_color = []
        for i, view in enumerate(views):
            img = np.array(view["img"]).transpose(1, 2, 0)
            # save_path = osp.join(save_dir, str(idx), f"{'_'.join(view_name(view).split('/')[1:])}.jpg")
            save_path = osp.join(save_dir, str(idx), f"{i}_{view['label']}")
            # img=cv2.COLOR_RGB2BGR(img)
            img = img[..., ::-1]
            img = (img + 1) / 2
            cv2.imwrite(save_path, img * 255)
            print(f"save to {save_path}")
            img = img[..., ::-1]
            pts3d = np.array(view["pts3d"]).reshape(-1, 3)
            pct = trimesh.PointCloud(pts3d, colors=img.reshape(-1, 3))
            pct.export(save_path.replace(".jpg", ".ply"))
            all_pts.append(pts3d)
            all_color.append(img.reshape(-1, 3))
        all_pts = np.concatenate(all_pts, axis=0)
        all_color = np.concatenate(all_color, axis=0)
        pct = trimesh.PointCloud(all_pts, all_color)
        pct.export(osp.join(save_dir, str(idx), f"all.ply"))
