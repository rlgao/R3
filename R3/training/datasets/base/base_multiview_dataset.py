import PIL
import types
import torchvision
import numpy as np
import torch
import random
import itertools
from R3.training.datasets.base.easy_dataset import (
    EasyDataset,
)  # here we use fast's EasyDataset
from R3.training.datasets.utils.transforms import ImgNorm, SeqColorJitter
from R3.training.utils.geometry import depthmap_to_absolute_camera_coordinates
import R3.training.datasets.utils.cropping as cropping
from R3.training.datasets.utils.corr import extract_correspondences_from_pts3d


def get_ray_map(c2w1, c2w2, intrinsics, h, w):
    c2w = np.linalg.inv(c2w1) @ c2w2
    i, j = np.meshgrid(np.arange(w), np.arange(h), indexing="xy")
    grid = np.stack([i, j, np.ones_like(i)], axis=-1)
    ro = c2w[:3, 3]
    rd = np.linalg.inv(intrinsics) @ grid.reshape(-1, 3).T
    rd = (c2w @ np.vstack([rd, np.ones_like(rd[0])])).T[:, :3].reshape(h, w, 3)
    rd = rd / np.linalg.norm(rd, axis=-1, keepdims=True)
    ro = np.broadcast_to(ro, (h, w, 3))
    ray_map = np.concatenate([ro, rd], axis=-1)
    return ray_map


def normalize_camera_pose_w_points(
    views,
    first_view_camera_pose_inv=None,
    median_dist=None,
    scale_stat="median",
):
    """Center camera poses at the first view and compute scene scale.

    Scale normalization (dividing by median_dist) is no longer applied here;
    the loss functions already normalise internally.  The computed median_dist
    is returned so that consumers (e.g. the Teacher model) can normalise on
    their own if needed.
    """
    if first_view_camera_pose_inv is None:
        first_view_camera_pose = views[0]["camera_pose"].copy()
        first_view_camera_pose_inv = np.linalg.inv(first_view_camera_pose)

    camera_poses = [first_view_camera_pose_inv @ view["camera_pose"] for view in views]
    camera_poses = np.stack(camera_poses, axis=0)

    if median_dist is None:
        for i, view in enumerate(views):
            view["camera_pose"] = camera_poses[i]

            pts3d, valid_mask = depthmap_to_absolute_camera_coordinates(**view)
            views[i]["pts3d"] = pts3d
            views[i]["valid_mask"] = valid_mask & np.isfinite(pts3d).all(axis=-1)

        all_pts3d = np.concatenate([view["pts3d"] for view in views], axis=0)
        all_valid_mask = np.concatenate([view["valid_mask"] for view in views], axis=0)
        valid_dist = np.linalg.norm(all_pts3d[all_valid_mask].reshape(-1, 3), axis=-1)
        if valid_dist.size == 0:
            median_dist = 1.0
        elif scale_stat == "median":
            median_dist = np.median(valid_dist)
        elif scale_stat == "mean":
            median_dist = np.mean(valid_dist)
        else:
            raise ValueError(f"Unsupported {scale_stat=}, expected 'median' or 'mean'")
        if (not np.isfinite(median_dist)) or (median_dist <= 1e-5):
            median_dist = 1.0

    # Only assign first-view-centered poses (no scale division).
    for i in range(len(views)):
        views[i]["camera_pose"] = camera_poses[i]

    return views, first_view_camera_pose_inv, median_dist


class BaseMultiViewDataset(EasyDataset):
    """Define all basic options.

    Usage:
        class MyDataset (BaseMultiViewDataset):
            def _get_views(self, idx, rng):
                # overload here
                views = []
                views.append(dict(img=, ...))
                return views
    """

    def __init__(
        self,
        *,  # only keyword arguments
        num_views=None,
        split=None,
        resolution=None,  # square_size or (width, height) or list of [(width,height), ...]
        transform=ImgNorm,
        aug_crop=False,
        n_corres=0,
        nneg=0,
        seed=None,
        allow_repeat=False,
        seq_aug_crop=True,
    ):
        assert num_views is not None, "undefined num_views"
        self.num_views = num_views
        self.split = split
        self._set_resolutions(resolution)

        self.n_corres = n_corres
        self.nneg = nneg
        assert (
            self.n_corres == "all"
            or isinstance(self.n_corres, int)
            or (isinstance(self.n_corres, list) and len(self.n_corres) == self.num_views)
        ), f"Error, n_corres should either be 'all', a single integer or a list of length {self.num_views}"
        assert self.nneg == 0 or self.n_corres != "all", "nneg should be 0 if n_corres is all"

        self.is_seq_color_jitter = False
        # st()
        if isinstance(transform, str):
            transform = eval(transform)

        # more robust than [[ transform == SeqColorJitter() ]]
        if isinstance(transform, types.FunctionType) and transform.__name__ == "SeqColorJitter":
            transform = SeqColorJitter()
            self.is_seq_color_jitter = True
        self.transform = transform

        self.aug_crop = aug_crop
        self.seed = seed
        self.allow_repeat = allow_repeat
        self.seq_aug_crop = seq_aug_crop

        self.cut_off = self.num_views if not self.allow_repeat else max(min(self.num_views // 3, 6), 3)

    def __len__(self):
        return len(self.scenes)

    @staticmethod
    def efficient_random_intervals(
        start,
        num_elements,
        interval_range,
        fixed_interval_prob=0.8,
        weights=None,
        seed=42,
    ):
        if random.random() < fixed_interval_prob:
            intervals = random.choices(interval_range, weights=weights) * (num_elements - 1)
        else:
            intervals = [random.choices(interval_range, weights=weights)[0] for _ in range(num_elements - 1)]
        return list(itertools.accumulate([start] + intervals))

    def sample_based_on_timestamps(self, i, timestamps, num_views, interval=1):
        time_diffs = np.abs(timestamps - timestamps[i])
        ids_candidate = np.where(time_diffs < interval)[0]
        ids_candidate = np.sort(ids_candidate)
        if (self.allow_repeat and len(ids_candidate) < num_views // 3) or (len(ids_candidate) < num_views):
            return []
        ids_sel_list = []
        ids_candidate_left = ids_candidate.copy()
        while len(ids_candidate_left) >= num_views:
            ids_sel = np.random.choice(ids_candidate_left, num_views, replace=False)
            ids_sel_list.append(sorted(ids_sel))
            ids_candidate_left = np.setdiff1d(ids_candidate_left, ids_sel)

        if len(ids_candidate_left) > 0 and len(ids_candidate) >= num_views:
            ids_sel = np.concatenate(
                [
                    ids_candidate_left,
                    np.random.choice(
                        np.setdiff1d(ids_candidate, ids_candidate_left),
                        num_views - len(ids_candidate_left),
                        replace=False,
                    ),
                ]
            )
            ids_sel_list.append(sorted(ids_sel))

        if self.allow_repeat:
            ids_sel_list.append(sorted(np.random.choice(ids_candidate, num_views, replace=True)))

        # add sequences with fixed intervals (all possible intervals)
        pos_i = np.where(ids_candidate == i)[0][0]
        curr_interval = 1
        stop = len(ids_candidate) < num_views
        while not stop:
            pos_sel = [pos_i]
            count = 0
            while len(pos_sel) < num_views:
                if count % 2 == 0:
                    curr_pos_i = pos_sel[-1] + curr_interval
                    if curr_pos_i >= len(ids_candidate):
                        stop = True
                        break
                    pos_sel.append(curr_pos_i)
                else:
                    curr_pos_i = pos_sel[0] - curr_interval
                    if curr_pos_i < 0:
                        stop = True
                        break
                    pos_sel.insert(0, curr_pos_i)
                count += 1
            if not stop and len(pos_sel) == num_views:
                ids_sel = sorted([ids_candidate[pos] for pos in pos_sel])
                if ids_sel not in ids_sel_list:
                    ids_sel_list.append(ids_sel)
            curr_interval += 1
        return ids_sel_list

    @staticmethod
    def blockwise_shuffle(x, rng, block_shuffle):
        # if block_shuffle is None:
        return rng.permutation(x).tolist()

    # else:
    #     assert block_shuffle > 0
    #     blocks = [x[i : i + block_shuffle] for i in range(0, len(x), block_shuffle)]
    #     shuffled_blocks = [rng.permutation(block).tolist() for block in blocks]
    #     shuffled_list = [item for block in shuffled_blocks for item in block]
    #     return shuffled_list

    def get_seq_from_start_id(
        self,
        num_views,
        id_ref,
        ids_all,
        rng,
        min_interval=1,
        max_interval=15,
        video_prob=1.0,
        fix_interval_prob=0.5,
        block_shuffle=None,
    ):
        """
        args:
            num_views: number of views to return
            id_ref: the reference id (first id)
            ids_all: all the ids
            rng: random number generator
            max_interval: maximum interval between two views
        returns:
            pos: list of positions of the views in ids_all, i.e., index for ids_all
            is_video: True if the views are consecutive
        """
        assert min_interval > 0, f"min_interval should be > 0, got {min_interval}"
        assert min_interval <= max_interval, (
            f"min_interval should be <= max_interval, got {min_interval} and {max_interval}"
        )
        assert id_ref in ids_all
        pos_ref = ids_all.index(id_ref)
        all_possible_pos = np.arange(pos_ref, len(ids_all))

        remaining_sum = len(ids_all) - 1 - pos_ref

        if remaining_sum >= num_views - 1:
            if remaining_sum == num_views - 1:
                assert ids_all[-num_views] == id_ref
                return [pos_ref + i for i in range(num_views)], True
            max_interval = min(max_interval, 2 * remaining_sum // (num_views - 1))
            intervals = [rng.choice(range(min_interval, max_interval + 1)) for _ in range(num_views - 1)]

            # if video or collection
            if rng.random() < video_prob:
                # if fixed interval or random
                if rng.random() < fix_interval_prob:
                    # regular interval
                    fixed_interval = rng.choice(
                        range(
                            1,
                            min(remaining_sum // (num_views - 1) + 1, max_interval + 1),
                        )
                    )
                    intervals = [fixed_interval for _ in range(num_views - 1)]
                is_video = True
            else:
                is_video = False

            pos = list(itertools.accumulate([pos_ref] + intervals))
            pos = [p for p in pos if p < len(ids_all)]
            pos_candidates = [p for p in all_possible_pos if p not in pos]
            pos = pos + rng.choice(pos_candidates, num_views - len(pos), replace=False).tolist()

            pos = sorted(pos) if is_video else self.blockwise_shuffle(pos, rng, block_shuffle)
        else:
            # assert self.allow_repeat
            uniq_num = max(remaining_sum, 1)  # ensure uniq_num >= 1
            new_pos_ref = rng.choice(np.arange(pos_ref + 1))
            new_remaining_sum = len(ids_all) - 1 - new_pos_ref

            # ensure uniq_num - 1 is not zero for division
            divisor = max(uniq_num - 1, 1)
            new_max_interval = min(max_interval, new_remaining_sum // divisor)
            new_intervals = [rng.choice(range(1, max(2, new_max_interval + 1))) for _ in range(divisor)]

            revisit_random = rng.random()
            video_random = rng.random()

            if rng.random() < fix_interval_prob and video_random < video_prob:
                # regular interval
                fixed_interval = rng.choice(range(1, max(2, new_max_interval + 1)))
                new_intervals = [fixed_interval for _ in range(divisor)]
            pos = list(itertools.accumulate([new_pos_ref] + new_intervals))
            pos = [p for p in pos if p < len(ids_all)]

            is_video = False
            if revisit_random < 0.5 or video_prob == 1.0:  # revisit, video / collection
                is_video = video_random < video_prob
                pos = self.blockwise_shuffle(pos, rng, block_shuffle) if not is_video else pos
                num_full_repeat = num_views // len(pos)
                pos = pos * num_full_repeat + pos[: num_views - len(pos) * num_full_repeat]
            elif revisit_random < 0.9:  # random
                pos = rng.choice(pos, num_views, replace=True).tolist()
            else:  # ordered
                pos = sorted(rng.choice(pos, num_views, replace=True).tolist())
        assert len(pos) == num_views
        return pos, is_video

    def get_img_and_ray_masks(self, is_metric, v, rng, p=[0.8, 0.15, 0.05]):
        # generate img mask and raymap mask
        if v == 0 or (not is_metric):
            img_mask = True
            raymap_mask = False
        else:
            # rand_val = rng.random()
            # if rand_val < p[0]:
            img_mask = True
            raymap_mask = False
            # elif rand_val < p[0] + p[1]:
            #     img_mask = False
            #     raymap_mask = True
            # else:
            #     img_mask = True
            #     raymap_mask = True
        return img_mask, raymap_mask

    def get_stats(self):
        return f"{len(self)} groups of views"

    def __repr__(self):
        resolutions_str = "[" + ";".join(f"{w}x{h}" for w, h in self._resolutions) + "]"
        return (
            f"""{type(self).__name__}({self.get_stats()},
            {self.num_views=},
            {self.split=},
            {self.seed=},
            resolutions={resolutions_str},
            {self.transform=})""".replace("self.", "")
            .replace("\n", "")
            .replace("   ", "")
        )

    def _get_views(self, idx, resolution, rng, num_views):
        raise NotImplementedError()

    def __getitem__(self, idx):
        # print("Receiving:" , idx)
        # print(idx)
        if isinstance(idx, (tuple, list, np.ndarray)):
            # the idx is specifying the aspect-ratio and/or num_views
            if len(idx) == 3:
                idx, ar_idx, nview = idx
            else:
                idx, ar_idx = idx
                nview = self.num_views
        else:
            assert len(self._resolutions) == 1
            ar_idx = 0
            nview = self.num_views

        assert nview >= 1
        # set-up the rng
        if self.seed:  # reseed for each __getitem__
            self._rng = np.random.default_rng(seed=self.seed + idx)
        elif not hasattr(self, "_rng"):
            seed = torch.randint(0, 2**32, (1,)).item()
            self._rng = np.random.default_rng(seed=seed)

        if self.aug_crop > 1 and self.seq_aug_crop:
            self.delta_target_resolution = self._rng.integers(0, self.aug_crop)

        # over-loaded code
        resolution = self._resolutions[ar_idx]  # DO NOT CHANGE THIS (compatible with BatchedRandomSampler)
        max_retries = 10
        last_error = None
        for _retry in range(max_retries + 1):
            try:
                views = self._get_views(idx, resolution, self._rng, nview)
                break
            except Exception as e:
                last_error = e
                print(f"Error in _get_views for idx {idx} (attempt {_retry + 1}/{max_retries + 1}): {e}")
                # Random jump so we escape a broken region in the same scene instead of hitting it repeatedly with a fixed stride.
                idx = int(self._rng.integers(0, len(self)))
                if self.seed:
                    self._rng = np.random.default_rng(seed=self.seed + idx)
        else:
            raise RuntimeError(f"Max retries ({max_retries}) exceeded in __getitem__. Last error: {last_error}")

        assert len(views) == nview

        if "camera_pose" not in views[0]:
            views[0]["camera_pose"] = np.ones((4, 4), dtype=np.float32)
        transform = SeqColorJitter() if self.is_seq_color_jitter else self.transform

        for v, view in enumerate(views):
            assert "pts3d" not in view, (
                f"pts3d should not be there, they will be computed afterwards based on intrinsics+depthmap for view {view_name(view)}"
            )
            view["idx"] = (idx, ar_idx, v)

            # encode the image
            width, height = view["img"].size

            view["true_shape"] = np.int32((height, width))
            # if self.is_seq_color_jitter:
            # st()
            # pass
            view["img"] = transform(view["img"])
            blk_img_flag = view["img"].max() == -1  # some training imgs are purely black.
            view["sky_mask"] = view["depthmap"] < 0

            assert "camera_intrinsics" in view
            if "camera_pose" not in view:
                view["camera_pose"] = np.full((4, 4), np.nan, dtype=np.float32)
            else:
                assert np.isfinite(view["camera_pose"]).all(), f"NaN in camera pose for view {view_name(view)}"

            # ray_map = get_ray_map(
            #     first_view_camera_pose,
            #     view["camera_pose"],
            #     view["camera_intrinsics"],
            #     height,
            #     width,
            # )
            # view["ray_map"] = ray_map.astype(np.float32)

            assert "pts3d" not in view
            assert "valid_mask" not in view
            assert np.isfinite(view["depthmap"]).all(), f"NaN in depthmap for view {view_name(view)}"
            pts3d, valid_mask = depthmap_to_absolute_camera_coordinates(**view)

            view["pts3d"] = pts3d
            view["valid_mask"] = valid_mask & np.isfinite(pts3d).all(axis=-1) & (not blk_img_flag)

            # TODO, add black check.
            if blk_img_flag:
                print(f"{view['dataset']}-{view['instance']}-{view['label']} is purely black!")

            # check all datatypes
            for key, val in view.items():
                res, err_msg = is_good_type(key, val)
                assert res, f"{err_msg} with {key}={val} for view {view_name(view)}"
            K = view["camera_intrinsics"]
            view["is_metric_scale"] = view["is_metric"]  # for loss compat issue

        views, _, scene_scale = normalize_camera_pose_w_points(
            views,
            scale_stat="median",
        )
        for view in views:
            view["scene_scale"] = np.float32(scene_scale)
        # print(
        #     f"[DEBUG][BaseMultiViewDataset.__getitem__] idx={idx} nview={nview} scene_scale={float(scene_scale):.6f}"
        # )

        if self.n_corres > 0:  # for mast3r training.
            ref_view = views[0]
            for view in views:
                corres1, corres2, valid = extract_correspondences_from_pts3d(
                    ref_view, view, self.n_corres, self._rng, nneg=self.nneg
                )
                view["corres"] = (corres1, corres2)
                view["valid_corres"] = valid

        # last thing done!
        for view in views:
            view["rng"] = int.from_bytes(self._rng.bytes(4), "big")
        return views

    def _set_resolutions(self, resolutions):
        assert resolutions is not None, "undefined resolution"

        if not isinstance(resolutions, list):
            resolutions = [resolutions]

        self._resolutions = []
        for resolution in resolutions:
            if isinstance(resolution, int):
                width = height = resolution
            else:
                width, height = resolution
            assert isinstance(width, int), f"Bad type for {width=} {type(width)=}, should be int"
            assert isinstance(height, int), f"Bad type for {height=} {type(height)=}, should be int"
            self._resolutions.append((width, height))

    def _crop_resize_if_necessary(self, image, depthmap, intrinsics, resolution, rng=None, info=None):
        """This function:
        - first downsizes the image with LANCZOS inteprolation,
          which is better than bilinear interpolation in
        """
        if not isinstance(image, PIL.Image.Image):
            image = PIL.Image.fromarray(image)

        # downscale with lanczos interpolation so that image.size == resolution
        # cropping centered on the principal point
        W, H = image.size
        cx, cy = intrinsics[:2, 2].round().astype(int)
        min_margin_x = min(cx, W - cx)
        min_margin_y = min(cy, H - cy)
        # st()
        assert min_margin_x > W / 5, f"Bad principal point in view={info}"
        assert min_margin_y > H / 5, f"Bad principal point in view={info}"
        # the new window will be a rectangle of size (2*min_margin_x, 2*min_margin_y) centered on (cx,cy)
        l, t = cx - min_margin_x, cy - min_margin_y
        r, b = cx + min_margin_x, cy + min_margin_y
        crop_bbox = (l, t, r, b)
        image, depthmap, intrinsics = cropping.crop_image_depthmap(image, depthmap, intrinsics, crop_bbox)

        # transpose the resolution if necessary
        W, H = image.size  # new size

        # high-quality Lanczos down-scaling
        target_resolution = np.array(resolution)
        if self.aug_crop > 1:
            target_resolution += (
                rng.integers(0, self.aug_crop) if not self.seq_aug_crop else self.delta_target_resolution
            )
        image, depthmap, intrinsics = cropping.rescale_image_depthmap(image, depthmap, intrinsics, target_resolution)

        # actual cropping (if necessary) with bilinear interpolation
        intrinsics2 = cropping.camera_matrix_of_crop(intrinsics, image.size, resolution, offset_factor=0.5)
        crop_bbox = cropping.bbox_from_intrinsics_in_out(intrinsics, intrinsics2, resolution)
        image, depthmap, intrinsics2 = cropping.crop_image_depthmap(image, depthmap, intrinsics, crop_bbox)

        return image, depthmap, intrinsics2


def is_good_type(key, v):
    """returns (is_good, err_msg)"""
    if isinstance(v, (str, int, tuple)):
        return True, None
    if v.dtype not in (np.float32, torch.float32, bool, np.int32, np.int64, np.uint8):
        return False, f"bad {v.dtype=}"
    return True, None


def view_name(view, batch_index=None):
    def sel(x):
        return x[batch_index] if batch_index not in (None, slice(None)) else x

    db = sel(view["dataset"])
    label = sel(view["label"])
    instance = sel(view["instance"])
    return f"{db}/{label}/{instance}"

    # def get_seq_from_start_id(
    #     self,
    #     num_views,
    #     id_ref,
    #     ids_all,
    #     rng,
    #     min_interval=1,
    #     max_interval=25,
    #     video_prob=0.5,
    #     fix_interval_prob=0.5,
    #     block_shuffle=None,
    # ):
    #     """
    #     Optimized version to generate a sequence of view indices from a starting ID.

    #     This function is refactored for clarity, efficiency, and robustness by replacing
    #     complex interval accumulation and patching with direct NumPy sampling.

    #     args:
    #         num_views: number of views to return
    #         id_ref: the reference id (first id)
    #         ids_all: all the ids
    #         rng: numpy.random.Generator instance
    #         min_interval: minimum interval between two views (used for fixed-interval videos)
    #         max_interval: maximum interval between two views (used for fixed-interval videos)
    #         video_prob: probability of generating an ordered "video" sequence
    #         fix_interval_prob: probability of a video having a fixed interval
    #     returns:
    #         pos: list of positions (indices) of the views in ids_all
    #         is_video: True if the views are ordered/sequential
    #     """
    #     # --- Input Validation and Setup ---
    #     assert min_interval > 0, f"min_interval must be > 0, got {min_interval}"
    #     assert min_interval <= max_interval, f"min_interval must be <= max_interval"

    #     try:
    #         pos_ref = ids_all.index(id_ref)
    #     except ValueError:
    #         raise ValueError(f"id_ref {id_ref} not found in ids_all.")

    #     if num_views <= 1:
    #         return [pos_ref], True

    #     num_indices_to_sample = num_views - 1
    #     num_remaining_indices = len(ids_all) - 1 - pos_ref

    #     # --- Case 1: Sufficient unique frames are available ---
    #     if num_remaining_indices >= num_indices_to_sample:
    #         is_video = rng.random() < video_prob
    #         available_indices = np.arange(pos_ref + 1, len(ids_all))

    #         if is_video:
    #             # --- Video Sequence (Ordered) ---
    #             # For simplicity and robustness, random-interval videos are generated by
    #             # direct sampling and sorting, which is a more stable approach than
    #             # accumulating random intervals. The fixed-interval logic is preserved.
    #             if rng.random() < fix_interval_prob:
    #                 # Max possible interval to stay within bounds
    #                 max_allowable_interval = (
    #                     num_remaining_indices // num_indices_to_sample
    #                 )
    #                 upper_bound = min(max_allowable_interval, max_interval)

    #                 # Ensure a valid interval can be chosen
    #                 if upper_bound >= min_interval:
    #                     interval = rng.integers(
    #                         min_interval, upper_bound, endpoint=True
    #                     )
    #                     pos = [pos_ref + i * interval for i in range(num_views)]
    #                     return pos, True

    #             # Fallback for random-interval video or if fixed interval is not possible
    #             sampled_indices = rng.choice(
    #                 available_indices, size=num_indices_to_sample, replace=False
    #             )
    #             pos = sorted([pos_ref] + sampled_indices.tolist())

    #         else:
    #             # --- Collection (Shuffled, Non-Video) ---
    #             sampled_indices = rng.choice(
    #                 available_indices, size=num_indices_to_sample, replace=False
    #             )
    #             pos = [pos_ref] + sampled_indices.tolist()
    #             rng.shuffle(pos)

    #     # --- Case 2: Not enough unique frames, must sample with replacement ---
    #     else:
    #         is_video = rng.random() < video_prob
    #         # The pool for resampling includes all frames from the reference to the end
    #         pool = np.arange(pos_ref, len(ids_all))

    #         pos = rng.choice(pool, size=num_views, replace=True).tolist()

    #         if is_video:
    #             # For a "video-like" sequence with repetition, sort the result
    #             pos.sort()
    #         # If not a video, the result from rng.choice is already randomly ordered

    #     assert len(pos) == num_views
    #     return pos, is_video
