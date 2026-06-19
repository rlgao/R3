# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
#
# --------------------------------------------------------
# Implementation of DUSt3R training losses
# --------------------------------------------------------
from copy import copy, deepcopy
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from R3.training.utils.geometry import (
    geotrf,
    inv,
)
from R3.training.loss.utils import (
    camera_loss,
    depth_loss,
    camera_loss_pts3d,
    rel_camera_loss,
)


from R3.training.loss.da3_teacher import DA3Teacher
from R3.training.loss.pose_utils import reconstruct_camera_sequence_from_rel_pose

_DA3_TEACHER_CACHE = {}
synthetic_dataset_tokens = {
    "aria",
    "mvs_synth",
    "omniworldgame",
    "unreal4k",
    "spring",
    "hypersim",
    "dynamic_replica",
    "virtualkitti2",
    "scannet++",
}


def _reduce_with_stat(values: torch.Tensor, scale_stat: str, dim: int) -> torch.Tensor:
    if scale_stat == "median":
        return values.median(dim=dim).values
    if scale_stat == "mean":
        return values.mean(dim=dim)
    raise ValueError(f"Unsupported {scale_stat=}, expected 'median' or 'mean'")


def _masked_reduce_with_stat(
    values: torch.Tensor,
    mask: torch.Tensor,
    scale_stat: str,
    eps: float = 1e-2,
    return_has_values: bool = False,
) -> torch.Tensor:
    scales = []
    has_values = []
    for b_idx in range(values.shape[0]):
        curr = values[b_idx][mask[b_idx]]
        if curr.numel() == 0:
            scale = values.new_tensor(eps)
            has_values.append(False)
        elif scale_stat == "median":
            scale = curr.median()
            has_values.append(True)
        elif scale_stat == "mean":
            scale = curr.mean()
            has_values.append(True)
        else:
            raise ValueError(f"Unsupported {scale_stat=}, expected 'median' or 'mean'")
        scales.append(scale)
    reduced = torch.stack(scales, dim=0).clamp(min=eps, max=1e3)
    has_values = torch.tensor(has_values, dtype=torch.bool, device=values.device)
    if return_has_values:
        return reduced, has_values
    return reduced


def _expand_dataset_names(dataset_info, batch_size: int) -> List[str]:
    if isinstance(dataset_info, str):
        dataset_names = [dataset_info] * batch_size
    elif isinstance(dataset_info, (list, tuple)):
        dataset_names = list(dataset_info)
    elif isinstance(dataset_info, np.ndarray):
        dataset_names = dataset_info.tolist()
    else:
        dataset_names = ["unknown"] * batch_size

    if len(dataset_names) < batch_size:
        dataset_names = dataset_names + [str(dataset_names[-1])] * (batch_size - len(dataset_names))
    if len(dataset_names) > batch_size:
        dataset_names = dataset_names[:batch_size]
    return dataset_names


def _is_synthetic_dataset_name(dataset_name: str, synthetic_dataset_tokens) -> bool:
    if dataset_name is None:
        return False
    name = str(dataset_name).lower()
    return any(token in name for token in synthetic_dataset_tokens)


def _get_synthetic_batch_mask(gts, batch_size: int, device, synthetic_dataset_tokens):
    dataset_info = gts[0].get("dataset", None)
    dataset_names = _expand_dataset_names(dataset_info, batch_size)
    synth = [_is_synthetic_dataset_name(str(name), synthetic_dataset_tokens) for name in dataset_names]
    return dataset_names, torch.tensor(synth, dtype=torch.bool, device=device)


def _get_non_synthetic_batch_mask(gts, batch_size: int, device, synthetic_dataset_tokens):
    dataset_names, synth_mask = _get_synthetic_batch_mask(gts, batch_size, device, synthetic_dataset_tokens)
    return dataset_names, ~synth_mask


def _log_scale_detail(details: dict, scope_name: str, metric_name: str, value: torch.Tensor) -> None:
    # Log scale metrics under a dedicated namespace so dashboards can show them in a separate tab/group.
    details[f"{scope_name}_scales/{metric_name}"] = float(value.detach())


class LLoss(nn.Module):
    """L-norm loss"""

    def __init__(self, reduction="mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, a, b):
        assert a.shape == b.shape and a.ndim >= 2 and 1 <= a.shape[-1] <= 3, f"Bad shape = {a.shape}"
        dist = self.distance(a, b)
        assert dist.ndim == a.ndim - 1  # one dimension less
        if self.reduction == "none":
            return dist
        if self.reduction == "sum":
            return dist.sum()
        if self.reduction == "mean":
            return dist.mean() if dist.numel() > 0 else dist.new_zeros(())
        raise ValueError(f"bad {self.reduction=} mode")

    def distance(self, a, b):
        raise NotImplementedError()


class L21Loss(LLoss):
    """Euclidean distance between 3d points"""

    def distance(self, a, b):
        return torch.norm(a - b, dim=-1)  # normalized L2 distance


L21 = L21Loss()


class Criterion(nn.Module):
    def __init__(self, criterion=None):
        super().__init__()
        assert isinstance(criterion, LLoss), f"{criterion} is not a proper criterion!"
        self.criterion = copy(criterion)

    def get_name(self):
        return f"{type(self).__name__}({self.criterion})"

    def with_reduction(self, mode):
        res = loss = deepcopy(self)
        while loss is not None:
            assert isinstance(loss, Criterion)
            loss.criterion.reduction = "none"  # make it return the loss for each sample
            loss = loss._loss2  # we assume loss is a Multiloss
        return res


class MultiLoss(nn.Module):
    """Easily combinable losses (also keep track of individual loss values):
        loss = MyLoss1() + 0.1*MyLoss2()
    Usage:
        Inherit from this class and override get_name() and compute_loss()
    """

    def __init__(self):
        super().__init__()
        self._alpha = 1
        self._loss2 = None

    def compute_loss(self, *args, **kwargs):
        raise NotImplementedError()

    def get_name(self):
        raise NotImplementedError()

    def __mul__(self, alpha):
        assert isinstance(alpha, (int, float))
        res = copy(self)
        res._alpha = alpha
        return res

    __rmul__ = __mul__  # same

    def __add__(self, loss2):
        assert isinstance(loss2, MultiLoss)
        res = cur = copy(self)
        # find the end of the chain
        while cur._loss2 is not None:
            cur = cur._loss2
        cur._loss2 = loss2
        return res

    def __repr__(self):
        name = self.get_name()
        if self._alpha != 1:
            name = f"{self._alpha:g}*{name}"
        if self._loss2:
            name = f"{name} + {self._loss2}"
        return name

    def forward(self, *args, **kwargs):
        loss = self.compute_loss(*args, **kwargs)
        if isinstance(loss, tuple):
            loss, details = loss
        elif loss.ndim == 0:
            details = {self.get_name(): float(loss)}
        else:
            details = {}
        loss = loss * self._alpha

        if self._loss2:
            loss2, details2 = self._loss2(*args, **kwargs)
            loss = loss + loss2
            details |= details2

        return loss, details


class CausalLoss(MultiLoss):
    def __init__(
        self,
        gradient_loss="grad",
        is_metric=True,
        token_loss_weight: float = 0.0,
        teacher_model_name: str = "/path/to/CUT3R/src/vggt.pt",
        depth_reweight: bool = False,
        use_rel_cam_loss: bool = False,
        rel_cam_loss_weight: float = 1.0,
        rel_cam_use_conf_weight: bool = True,
        rel_cam_conf_reg_weight: float = 0.01,
        rel_cam_conf_target: float = 0.3,
        scale_stat: str = "median",
        rel_cam_local_pair_weight: float = 0.0,
        rel_cam_local_pair_decay: float = 0.1,
        rel_cam_recon_score_mode: str = "auto",
        rel_cam_recon_candidate_selection: str = "translation",
        rel_cam_conf_calib_weight: float = 0.0,
        rel_cam_conf_calib_topn: int | str = "all",
        rel_cam_conf_calib_candidate_selection: str = "both",
        rel_cam_conf_calib_use_fov: bool = False,
        rel_cam_normalize_translation: bool = False,
        rel_cam_translation_norm_min: float = 1e-2,
        rel_cam_translation_err_clip: Optional[float] = 10,
        use_log_depth_regression: bool = False,
        scale_loss_weight: float = 0.0,
        aux_camera_loss_weight: float = 0.3,
        use_all_datasets=False,
    ):
        super().__init__()

        self.gradient_loss = gradient_loss
        self.is_metric = is_metric
        self.token_loss_weight = token_loss_weight
        self.teacher_model_name = teacher_model_name
        self.depth_reweight = depth_reweight
        self.use_rel_cam_loss = use_rel_cam_loss
        self.rel_cam_loss_weight = rel_cam_loss_weight
        self.rel_cam_use_conf_weight = rel_cam_use_conf_weight
        self.rel_cam_conf_reg_weight = rel_cam_conf_reg_weight
        self.rel_cam_conf_target = rel_cam_conf_target
        self.rel_cam_local_pair_weight = rel_cam_local_pair_weight
        self.rel_cam_local_pair_decay = rel_cam_local_pair_decay
        self.rel_cam_recon_score_mode = str(rel_cam_recon_score_mode)
        self.rel_cam_recon_candidate_selection = str(rel_cam_recon_candidate_selection)
        self.rel_cam_conf_calib_weight = rel_cam_conf_calib_weight
        self.rel_cam_conf_calib_topn = rel_cam_conf_calib_topn
        self.rel_cam_conf_calib_candidate_selection = str(rel_cam_conf_calib_candidate_selection)
        self.rel_cam_conf_calib_use_fov = rel_cam_conf_calib_use_fov
        self.rel_cam_normalize_translation = rel_cam_normalize_translation
        self.rel_cam_translation_norm_min = rel_cam_translation_norm_min
        self.rel_cam_translation_err_clip = rel_cam_translation_err_clip
        self.scale_stat = scale_stat
        self.use_log_depth_regression = use_log_depth_regression
        self.use_all_datasets = use_all_datasets
        self.synthetic_dataset_tokens = synthetic_dataset_tokens
        self.scale_loss_weight = scale_loss_weight
        self.aux_camera_loss_weight = aux_camera_loss_weight

    def get_name(self):
        return "CausalLoss"

    def get_pts3d_from_views(self, gt_views, dist_clip=None, local=False, key_word="pts3d"):
        """Get point clouds and valid masks for multiple views."""
        gt_pts_list = []
        valid_mask_list = []

        if key_word == "pts3d":
            mask_key_word = "valid_mask"
        elif key_word == "track":
            mask_key_word = "track_valid_mask"
        else:
            raise ValueError(f"Invalid key_word: {key_word}")

        if not local:  # compute the inverse transformation for the anchor view (first view)
            inv_matrix_anchor = inv(gt_views[0]["camera_pose"].float())

        for gt_view in gt_views:
            if local:
                # Rotate GT points to align with the local camera origin for supervision
                inv_matrix_local = inv(gt_view["camera_pose"].float())
                gt_pts = geotrf(inv_matrix_local, gt_view[key_word])  # Transform GT points to local view's origin
            else:
                # Use the anchor view (first view) transformation for global loss
                gt_pts = geotrf(inv_matrix_anchor, gt_view[key_word])  # Transform GT points to anchor view

            valid_gt = gt_view[mask_key_word].clone()

            if dist_clip is not None:
                dis = gt_pts.norm(dim=-1)
                valid_gt &= dis <= dist_clip

            gt_pts_list.append(gt_pts)
            valid_mask_list.append(valid_gt)

        gt_pts = torch.stack(gt_pts_list, dim=1)
        valid_masks = torch.stack(valid_mask_list, dim=1)

        return gt_pts, valid_masks

    def get_depth_from_views(self, gt_views, dist_clip=None):
        gt_pts_list = []
        valid_mask_list = []

        mask_key_word = "valid_mask"

        for gt_view in gt_views:
            gt_pts = gt_view["depthmap"]
            valid_gt = gt_view[mask_key_word].clone()

            if dist_clip is not None:
                dis = gt_pts.norm(dim=-1)
                valid_gt &= dis <= dist_clip

            gt_pts_list.append(gt_pts)
            valid_mask_list.append(valid_gt)

        gt_pts = torch.stack(gt_pts_list, dim=1)
        valid_masks = torch.stack(valid_mask_list, dim=1)

        return gt_pts, valid_masks

    def get_camera_from_views(self, gt_views):
        gt_extrinsic_list = []
        gt_intrinsic_list = []

        image_size_hw = gt_views[0]["img"].shape[-2:]
        for gt_view in gt_views:
            # Dataset camera_pose is cam2world (c2w).
            gt_extrinsic_list.append(gt_view["camera_pose"])
            gt_intrinsic_list.append(gt_view["camera_intrinsics"])

        gt_extrinsics = torch.stack(gt_extrinsic_list, dim=1)
        gt_intrinsics = torch.stack(gt_intrinsic_list, dim=1)

        return gt_extrinsics, gt_intrinsics, image_size_hw

    def compute_loss(self, gts, preds, **kw):
        details = {}
        self_name = type(self).__name__

        gt_pts3d_global, valid_mask_global = self.get_pts3d_from_views(gts, key_word="pts3d", **kw)  # B, N, H, W, C
        gt_depth, valid_mask_depth = self.get_depth_from_views(gts, **kw)  # B, N, H, W, C
        gt_extrinsics, gt_intrinsics, image_size_hw = self.get_camera_from_views(gts)

        pred_depth, pred_depth_conf = preds["depth"], preds["depth_conf"]
        pred_pose_enc_list = preds.get("pose_enc_list") or []
        has_relcam_outputs = (
            "rel_pose_enc_list" in preds
            and "rel_pose_conf_list" in preds
            and "rel_pose_mask_list" in preds
            and preds["rel_pose_enc_list"] is not None
            and preds["rel_pose_conf_list"] is not None
            and preds["rel_pose_mask_list"] is not None
        )
        if pred_pose_enc_list and isinstance(pred_pose_enc_list[0], torch.Tensor):
            device = pred_pose_enc_list[0].device
        elif has_relcam_outputs:
            device = preds["rel_pose_enc_list"][0].device
        elif pred_depth is not None:
            device = pred_depth.device
        else:
            device = gt_extrinsics.device

        if self.use_all_datasets:
            depth_supervision_mask = valid_mask_depth
        else:
            _, synth_batch_mask = _get_synthetic_batch_mask(
                gts, gt_depth.shape[0], device, self.synthetic_dataset_tokens
            )
            depth_supervision_mask = valid_mask_depth & synth_batch_mask[:, None, None, None]
        has_depth_supervision = bool(depth_supervision_mask.any().item())

        # use depth for shared scales since depth is more likely to be available and accurate for synthetic data, while pts3d might be missing or noisy.
        gt_depth_scale, gt_depth_has_values = _masked_reduce_with_stat(
            gt_depth,
            valid_mask_depth,
            self.scale_stat,
            return_has_values=True,
        )
        if pred_depth is not None:
            pred_depth_scale, pred_depth_has_values = _masked_reduce_with_stat(
                pred_depth,
                valid_mask_depth,
                self.scale_stat,
                return_has_values=True,
            )
        else:
            pred_depth_scale = torch.ones_like(gt_depth_scale)
            pred_depth_has_values = torch.zeros_like(gt_depth_has_values)
        _log_scale_detail(details, self_name, "gt_depth_scale_mean", gt_depth_scale.mean())
        _log_scale_detail(details, self_name, "gt_depth_scale_valid_ratio", gt_depth_has_values.float().mean())
        _log_scale_detail(details, self_name, "pred_depth_scale_mean", pred_depth_scale.mean())
        _log_scale_detail(details, self_name, "pred_depth_scale_valid_ratio", pred_depth_has_values.float().mean())
        if pred_depth is not None:
            _log_scale_detail(
                details,
                self_name,
                "pred_over_gt_depth_scale_mean",
                (pred_depth_scale / gt_depth_scale.clamp_min(1e-6)).mean(),
            )

        # loss for depth
        if pred_depth is not None and has_depth_supervision:
            loss_depth = depth_loss(
                pred_depth,
                pred_depth_conf,
                gt_depth,
                depth_supervision_mask,
                gradient_loss=self.gradient_loss,
                temporal_matching_loss=False,
                all_mean=True,
                valid_range=1.0,
                normalize_pred=True,
                normalize_gt=True,
                normalize_using_first_view=False,
                gt_pts3d_scale=gt_depth_scale,
                pred_pts3d_scale=pred_depth_scale,
                depth_reweight=self.depth_reweight,
                scale_stat=self.scale_stat,
                use_log_depth_regression=self.use_log_depth_regression,
            )
            gt_pts3d_scale = loss_depth["gt_pts3d_scale"]
            pred_pts3d_scale = loss_depth["pred_pts3d_scale"]
            # if gt_pts3d_scale is not None and pred_pts3d_scale is not None:
            #     print(
            #         "[DEBUG][CausalLoss] depth branch scales "
            #         f"gt={gt_pts3d_scale.detach().tolist()} "
            #         f"pred={pred_pts3d_scale.detach().tolist()}"
            #     )
        else:
            loss_depth = {
                "loss_conf": torch.tensor(0.0, device=device),
                "loss_grad": torch.tensor(0.0, device=device),
            }
            # print(
            #     "[DEBUG][CausalLoss] depth branch skipped for synthetic data since no valid gt depth available in the batch."
            # )
            gt_pts3d_scale = gt_depth_scale
            pred_pts3d_scale = pred_depth_scale

        _log_scale_detail(details, self_name, "gt_pts3d_scale_mean", gt_pts3d_scale.mean())
        _log_scale_detail(details, self_name, "pred_pts3d_scale_mean", pred_pts3d_scale.mean())
        _log_scale_detail(
            details,
            self_name,
            "pred_over_gt_pts3d_scale_mean",
            (pred_pts3d_scale / gt_pts3d_scale.clamp_min(1e-6)).mean(),
        )

        pose_scale_valid_mask = gt_depth_has_values & pred_depth_has_values
        _log_scale_detail(details, self_name, "pose_scale_valid_ratio", pose_scale_valid_mask.float().mean())
        _log_scale_detail(details, self_name, "pose_scale_skipped_count", (~pose_scale_valid_mask).float().sum())
        pose_gt_pts3d_scale = torch.where(pose_scale_valid_mask, gt_pts3d_scale, torch.ones_like(gt_pts3d_scale))
        pose_pred_pts3d_scale = torch.where(pose_scale_valid_mask, pred_pts3d_scale, torch.ones_like(pred_pts3d_scale))

        gt_cam_t_norm = gt_extrinsics[..., :3, 3].norm(dim=-1)
        valid_cam_mask = torch.ones_like(gt_cam_t_norm, dtype=torch.bool)
        gt_cam_scale = _masked_reduce_with_stat(gt_cam_t_norm, valid_cam_mask, self.scale_stat, eps=1e-6)
        _log_scale_detail(details, self_name, "gt_cam_scale_mean", gt_cam_scale.mean())

        if pred_pose_enc_list and isinstance(pred_pose_enc_list[-1], torch.Tensor):
            pred_cam_t_norm = pred_pose_enc_list[-1][..., :3].norm(dim=-1)
            pred_cam_scale = _masked_reduce_with_stat(pred_cam_t_norm, valid_cam_mask, self.scale_stat, eps=1e-6)
            _log_scale_detail(details, self_name, "pred_cam_scale_mean", pred_cam_scale.mean())
            _log_scale_detail(
                details,
                self_name,
                "pred_over_gt_cam_scale_mean",
                (pred_cam_scale / gt_cam_scale.clamp_min(1e-6)).mean(),
            )

        loss_camera = None
        loss_camera_pts3d = None
        loss_camera_aux = None
        if not has_relcam_outputs:
            # Use absolute-camera supervision only when running an absolute camera decoder.
            loss_camera = camera_loss(
                pred_pose_enc_list,
                gt_extrinsics,
                gt_intrinsics,
                image_size_hw,
                loss_type="l1",
                gt_pts3d_scale=pose_gt_pts3d_scale,
                pred_pts3d_scale=pose_pred_pts3d_scale,
                pose_encoding_type="relT_quaR_FoV",
                sample_mask=pose_scale_valid_mask,
            )

            gt_pts3d_local, valid_mask_local = self.get_pts3d_from_views(gts, local=True, key_word="pts3d", **kw)
            loss_camera_pts3d = camera_loss_pts3d(
                pred_pose_enc_list,
                gt_pts3d_local,
                valid_mask_local,
                gt_extrinsics,
                gt_intrinsics,
                image_size_hw,
                gt_pts3d_scale=pose_gt_pts3d_scale,
                pred_pts3d_scale=pose_pred_pts3d_scale,
                num_samples=4096,
                weight_pts3d=2.0,
                sample_mask=pose_scale_valid_mask,
            )

            if "pose_enc_list_aux" in preds:
                pred_pose_enc_list_aux = preds["pose_enc_list_aux"]
                loss_camera_aux = camera_loss(
                    pred_pose_enc_list_aux,
                    gt_extrinsics,
                    gt_intrinsics,
                    image_size_hw,
                    loss_type="l1",
                    gt_pts3d_scale=pose_gt_pts3d_scale,
                    pred_pts3d_scale=pose_pred_pts3d_scale,
                    pose_encoding_type="relT_quaR_FoV",
                    sample_mask=pose_scale_valid_mask,
                )

        # Extract is_video flag. After default_collate it becomes a BoolTensor.
        raw_is_video = gts[0].get("is_video", None) if gts else None
        if isinstance(raw_is_video, torch.Tensor):
            batch_is_video = bool(raw_is_video.all().item())
        elif isinstance(raw_is_video, (list, tuple)):
            batch_is_video = all(raw_is_video)
        else:
            batch_is_video = raw_is_video

        loss_rel_camera = None
        loss_recon_camera = None
        loss_recon_camera_top3 = None
        loss_conf_calib_camera = None
        if self.use_rel_cam_loss and has_relcam_outputs:
            pred_rel_conf_t_list = preds.get("rel_pose_conf_t_list")
            pred_rel_conf_r_list = preds.get("rel_pose_conf_r_list")
            loss_rel_camera = rel_camera_loss(
                preds["rel_pose_enc_list"],
                preds["rel_pose_conf_list"],
                preds["rel_pose_mask_list"],
                gt_extrinsics,
                gt_intrinsics,
                image_size_hw,
                gt_pts3d_scale=pose_gt_pts3d_scale,
                pred_pts3d_scale=pose_pred_pts3d_scale,
                loss_type="l1",
                use_conf_weight=self.rel_cam_use_conf_weight,
                conf_reg_weight=self.rel_cam_conf_reg_weight,
                local_pair_weight=self.rel_cam_local_pair_weight,
                local_pair_decay=self.rel_cam_local_pair_decay,
                is_video=batch_is_video,
                sample_mask=pose_scale_valid_mask,
                pred_rel_conf_t_list=pred_rel_conf_t_list,
                pred_rel_conf_r_list=pred_rel_conf_r_list,
                normalize_translation=self.rel_cam_normalize_translation,
                translation_norm_min=self.rel_cam_translation_norm_min,
                translation_err_clip=self.rel_cam_translation_err_clip,
            )

            with torch.no_grad():
                recon_pose_enc = reconstruct_camera_sequence_from_rel_pose(
                    preds["rel_pose_enc_list"][-1],
                    preds["rel_pose_conf_list"][-1],
                    preds["rel_pose_mask_list"][-1],
                    pred_rel_conf_t=pred_rel_conf_t_list[-1] if pred_rel_conf_t_list is not None else None,
                    pred_rel_conf_r=pred_rel_conf_r_list[-1] if pred_rel_conf_r_list is not None else None,
                    score_mode=self.rel_cam_recon_score_mode,
                    candidate_selection=self.rel_cam_recon_candidate_selection,
                )
                preds["rel_greedy_pose_enc"] = recon_pose_enc

                recon_pose_enc_top3 = reconstruct_camera_sequence_from_rel_pose(
                    preds["rel_pose_enc_list"][-1],
                    preds["rel_pose_conf_list"][-1],
                    preds["rel_pose_mask_list"][-1],
                    pred_rel_conf_t=pred_rel_conf_t_list[-1] if pred_rel_conf_t_list is not None else None,
                    pred_rel_conf_r=pred_rel_conf_r_list[-1] if pred_rel_conf_r_list is not None else None,
                    topn_conf=3,
                    score_mode=self.rel_cam_recon_score_mode,
                    candidate_selection=self.rel_cam_recon_candidate_selection,
                )
                preds["rel_top3_pose_enc"] = recon_pose_enc_top3

                loss_recon_camera = camera_loss(
                    [recon_pose_enc],
                    gt_extrinsics,
                    gt_intrinsics,
                    image_size_hw,
                    loss_type="l1",
                    gt_pts3d_scale=pose_gt_pts3d_scale,
                    pred_pts3d_scale=pose_pred_pts3d_scale,
                    pose_encoding_type="relT_quaR_FoV",
                    sample_mask=pose_scale_valid_mask,
                )
                loss_recon_camera_top3 = camera_loss(
                    [recon_pose_enc_top3],
                    gt_extrinsics,
                    gt_intrinsics,
                    image_size_hw,
                    loss_type="l1",
                    gt_pts3d_scale=pose_gt_pts3d_scale,
                    pred_pts3d_scale=pose_pred_pts3d_scale,
                    pose_encoding_type="relT_quaR_FoV",
                    sample_mask=pose_scale_valid_mask,
                )

            if self.rel_cam_conf_calib_weight > 0.0:
                if pred_rel_conf_t_list is None or pred_rel_conf_r_list is None:
                    raise ValueError(
                        "rel_cam_conf_calib_weight requires split confidence predictions "
                        "(rel_pose_conf_t_list and rel_pose_conf_r_list)."
                    )

                conf_calib_topn = self.rel_cam_conf_calib_topn
                if isinstance(conf_calib_topn, str):
                    if conf_calib_topn != "all":
                        raise ValueError(
                            "rel_cam_conf_calib_topn must be an integer or 'all', "
                            f"got {conf_calib_topn!r}."
                        )
                else:
                    conf_calib_topn = int(conf_calib_topn)

                conf_calib_pose_enc = reconstruct_camera_sequence_from_rel_pose(
                    preds["rel_pose_enc_list"][-1].detach(),
                    preds["rel_pose_conf_list"][-1].detach(),
                    preds["rel_pose_mask_list"][-1],
                    pred_rel_conf_t=pred_rel_conf_t_list[-1],
                    pred_rel_conf_r=pred_rel_conf_r_list[-1],
                    topn_conf=conf_calib_topn,
                    score_mode="separate",
                    candidate_selection=self.rel_cam_conf_calib_candidate_selection,
                )
                loss_conf_calib_camera = camera_loss(
                    [conf_calib_pose_enc],
                    gt_extrinsics,
                    gt_intrinsics,
                    image_size_hw,
                    loss_type="l1",
                    gt_pts3d_scale=pose_gt_pts3d_scale,
                    pred_pts3d_scale=pose_pred_pts3d_scale,
                    pose_encoding_type="relT_quaR_FoV",
                    weight_fl=1.0 if self.rel_cam_conf_calib_use_fov else 0.0,
                    sample_mask=pose_scale_valid_mask,
                )

        # --- Scale head loss (metric datasets only) ---
        loss_scale = None
        if self.scale_loss_weight > 0.0 and "scale_pred" in preds and preds["scale_pred"] is not None:
            scale_pred = preds["scale_pred"]  # (B,)
            eps = 1e-6

            # GT ratio: factor to convert predicted depth → metric depth.
            gt_scale_ratio = (gt_pts3d_scale / pred_pts3d_scale.detach()).clamp(min=eps, max=1e4)

            # Only supervise on metric datasets.
            raw_is_metric = gts[0].get("is_metric", None)
            if isinstance(raw_is_metric, torch.Tensor):
                metric_mask = raw_is_metric.bool()
            elif raw_is_metric is not None:
                metric_mask = torch.tensor(raw_is_metric, dtype=torch.bool, device=device)
            else:
                metric_mask = torch.ones(scale_pred.shape[0], dtype=torch.bool, device=device)

            valid_scale_mask = metric_mask & pose_scale_valid_mask

            if valid_scale_mask.any():
                log_pred = torch.log(scale_pred[valid_scale_mask].clamp(min=eps))
                log_gt = torch.log(gt_scale_ratio[valid_scale_mask].clamp(min=eps))
                loss_scale = F.l1_loss(log_pred, log_gt)
            else:
                # Zero loss but keep gradient connection for DDP.
                loss_scale = 0.0 * scale_pred.sum()

        # total loss
        pts3d_loss = +loss_depth["loss_conf"] + loss_depth["loss_grad"]
        if self.use_rel_cam_loss and loss_rel_camera is not None:
            total_loss = pts3d_loss + self.rel_cam_loss_weight * loss_rel_camera["loss_rel_camera"]
            if loss_conf_calib_camera is not None:
                total_loss = (
                    total_loss
                    + self.rel_cam_conf_calib_weight * loss_conf_calib_camera["loss_camera"]
                )
        else:
            if has_relcam_outputs:
                raise ValueError(
                    "Relative-camera decoder outputs are present but relative camera loss is disabled or unavailable. "
                    "Absolute camera loss is disabled for relcam decoder runs; enable use_rel_cam_loss and provide rel_pose_* predictions."
                )
            total_loss = pts3d_loss + loss_camera["loss_camera"] + loss_camera_pts3d["loss_camera_pts3d"]
            if loss_camera_aux is not None and self.aux_camera_loss_weight > 0:
                total_loss = total_loss + self.aux_camera_loss_weight * loss_camera_aux["loss_camera"]

        if loss_scale is not None:
            total_loss = total_loss + self.scale_loss_weight * loss_scale

        # logs
        details[self_name + "_pts3d_loss" + "/00"] = float(pts3d_loss.detach())

        details[self_name + "_depth_loss" + "_conf" + "/00"] = float(loss_depth["loss_conf"].detach())
        details[self_name + "_depth_loss" + "_grad" + "/00"] = float(loss_depth["loss_grad"].detach())

        if loss_camera is not None and loss_camera_pts3d is not None:
            details[self_name + "_camera_loss" + "_loss_camera" + "/00"] = float(loss_camera["loss_camera"].detach())
            details[self_name + "_camera_loss" + "_loss_T" + "/00"] = float(loss_camera["loss_T"].detach())
            details[self_name + "_camera_loss" + "_loss_R" + "/00"] = float(loss_camera["loss_R"].detach())
            details[self_name + "_camera_loss" + "_loss_fl" + "/00"] = float(loss_camera["loss_fl"].detach())
            details[self_name + "_camera_loss" + "_loss_pts3d" + "/00"] = float(
                loss_camera_pts3d["loss_camera_pts3d"].detach()
            )

        if loss_rel_camera is not None:
            details[self_name + "_rel_camera_loss" + "_loss_camera" + "/00"] = float(
                loss_rel_camera["loss_rel_camera"].detach()
            )
            details[self_name + "_rel_camera_loss" + "_loss_T" + "/00"] = float(loss_rel_camera["loss_rel_T"].detach())
            details[self_name + "_rel_camera_loss" + "_loss_R" + "/00"] = float(loss_rel_camera["loss_rel_R"].detach())
            details[self_name + "_rel_camera_loss" + "_loss_fl" + "/00"] = float(
                loss_rel_camera["loss_rel_fl"].detach()
            )
            details[self_name + "_rel_camera_loss" + "_loss_conf_reg" + "/00"] = float(
                loss_rel_camera["loss_rel_conf_reg"].detach()
            )
            details[self_name + "_rel_camera_loss" + "_conf_mean" + "/00"] = float(
                loss_rel_camera["loss_rel_conf_mean"].detach()
            )
            if loss_rel_camera.get("uses_split_confidence"):
                details[self_name + "_rel_camera_loss" + "_loss_conf_reg_t" + "/00"] = float(
                    loss_rel_camera["loss_rel_conf_reg_t"].detach()
                )
                details[self_name + "_rel_camera_loss" + "_loss_conf_reg_r" + "/00"] = float(
                    loss_rel_camera["loss_rel_conf_reg_r"].detach()
                )
                details[self_name + "_rel_camera_loss" + "_conf_mean_t" + "/00"] = float(
                    loss_rel_camera["loss_rel_conf_mean_t"].detach()
                )
                details[self_name + "_rel_camera_loss" + "_conf_mean_r" + "/00"] = float(
                    loss_rel_camera["loss_rel_conf_mean_r"].detach()
                )

        if loss_recon_camera is not None:
            details[self_name + "_recon_camera_loss" + "_loss_camera" + "/00"] = float(
                loss_recon_camera["loss_camera"].detach()
            )
            details[self_name + "_recon_camera_loss" + "_loss_T" + "/00"] = float(loss_recon_camera["loss_T"].detach())
            details[self_name + "_recon_camera_loss" + "_loss_R" + "/00"] = float(loss_recon_camera["loss_R"].detach())
            details[self_name + "_recon_camera_loss" + "_loss_fl" + "/00"] = float(
                loss_recon_camera["loss_fl"].detach()
            )

        if loss_recon_camera_top3 is not None:
            details[self_name + "_recon_camera_loss_top3" + "_loss_camera" + "/00"] = float(
                loss_recon_camera_top3["loss_camera"].detach()
            )
            details[self_name + "_recon_camera_loss_top3" + "_loss_T" + "/00"] = float(
                loss_recon_camera_top3["loss_T"].detach()
            )
            details[self_name + "_recon_camera_loss_top3" + "_loss_R" + "/00"] = float(
                loss_recon_camera_top3["loss_R"].detach()
            )
            details[self_name + "_recon_camera_loss_top3" + "_loss_fl" + "/00"] = float(
                loss_recon_camera_top3["loss_fl"].detach()
            )

        if loss_conf_calib_camera is not None:
            details[self_name + "_conf_calib_loss" + "_loss_camera" + "/00"] = float(
                loss_conf_calib_camera["loss_camera"].detach()
            )
            details[self_name + "_conf_calib_loss" + "_loss_T" + "/00"] = float(
                loss_conf_calib_camera["loss_T"].detach()
            )
            details[self_name + "_conf_calib_loss" + "_loss_R" + "/00"] = float(
                loss_conf_calib_camera["loss_R"].detach()
            )
            details[self_name + "_conf_calib_loss" + "_loss_fl" + "/00"] = float(
                loss_conf_calib_camera["loss_fl"].detach()
            )

        if loss_camera_aux is not None:
            details[self_name + "_camera_loss_aux" + "_loss_camera" + "/00"] = float(
                loss_camera_aux["loss_camera"].detach()
            )
            details[self_name + "_camera_loss_aux" + "_loss_T" + "/00"] = float(loss_camera_aux["loss_T"].detach())
            details[self_name + "_camera_loss_aux" + "_loss_R" + "/00"] = float(loss_camera_aux["loss_R"].detach())
            details[self_name + "_camera_loss_aux" + "_loss_fl" + "/00"] = float(loss_camera_aux["loss_fl"].detach())

        if loss_scale is not None:
            details[self_name + "_scale_loss/00"] = float(loss_scale.detach())
        if "scale_pred" in preds and preds["scale_pred"] is not None:
            details[self_name + "_scale_pred_mean/00"] = float(preds["scale_pred"].detach().mean())

        return total_loss, details


_DA3_MODEL_CACHE = {}


class DA3DistillationLoss(MultiLoss):
    def __init__(
        self,
        teacher_config_path: str,
        teacher_weights_path: str = None,
        aux_loss_weight: float = 1.0,
        cosine_loss_weight: float = 0.0,
        export_feat_layers: List[int] = None,
        disable_depth_head: bool = True,
        offload_teacher_to_cpu: bool = False,
        depth_reweight: bool = False,
        scale_stat: str = "median",
        use_log_depth_regression: bool = False,
    ):
        super().__init__()
        self.teacher_config_path = teacher_config_path
        self.teacher_weights_path = teacher_weights_path
        self.aux_loss_weight = aux_loss_weight
        self.cosine_loss_weight = cosine_loss_weight
        self.export_feat_layers = export_feat_layers if export_feat_layers is not None else []
        self.disable_depth_head = disable_depth_head
        self.offload_teacher_to_cpu = offload_teacher_to_cpu
        self.depth_reweight = depth_reweight
        self.scale_stat = scale_stat
        self.use_log_depth_regression = use_log_depth_regression
        self.vis_count = 0
        self.synthetic_dataset_tokens = synthetic_dataset_tokens

    def _get_teacher_model(self, device: torch.device):
        cache_key = (
            self.teacher_config_path,
            self.teacher_weights_path,
            self.disable_depth_head,
            self.offload_teacher_to_cpu,
            device.type,
            device.index,
        )

        if cache_key not in _DA3_TEACHER_CACHE:
            # Use hardcoded checkpoint path as requested
            ckpt_path = self.teacher_weights_path
            print(f"Initializing DA3Teacher from {ckpt_path}...")

            teacher = DA3Teacher(
                checkpoint_path=ckpt_path,
                device=device,
                export_feat_layers=self.export_feat_layers,
                disable_depth_head=self.disable_depth_head,
                offload_to_cpu=self.offload_teacher_to_cpu,
            )
            _DA3_TEACHER_CACHE[cache_key] = teacher

        return _DA3_TEACHER_CACHE[cache_key]

    def get_name(self):
        return "DA3DistillationLoss"

    def get_depth_from_views(self, gt_views, dist_clip=None):
        gt_pts_list = []
        valid_mask_list = []
        mask_key_word = "valid_mask"

        for gt_view in gt_views:
            gt_pts = gt_view["depthmap"]
            valid_gt = gt_view[mask_key_word].clone()

            if dist_clip is not None:
                dis = gt_pts.norm(dim=-1)
                valid_gt &= dis <= dist_clip

            gt_pts_list.append(gt_pts)
            valid_mask_list.append(valid_gt)

        gt_pts = torch.stack(gt_pts_list, dim=1)
        valid_masks = torch.stack(valid_mask_list, dim=1)

        return gt_pts, valid_masks

    def get_camera_from_views(self, gt_views):
        gt_extrinsic_list = []
        gt_intrinsic_list = []

        image_size_hw = gt_views[0]["img"].shape[-2:]
        for gt_view in gt_views:
            gt_extrinsic_list.append(gt_view["camera_pose"])
            gt_intrinsic_list.append(gt_view["camera_intrinsics"])

        gt_extrinsics = torch.stack(gt_extrinsic_list, dim=1)
        gt_intrinsics = torch.stack(gt_intrinsic_list, dim=1)

        return gt_extrinsics, gt_intrinsics, image_size_hw

    def compute_loss(self, gts, preds, **kw):
        details = {}
        self_name = type(self).__name__
        # print(
        #     f"[DEBUG][DA3DistillationLoss] scale_stat={self.scale_stat} normalize_gt=False teacher_depth_reweight={self.depth_reweight}"
        # )

        if "aux" not in preds:
            return 0.0, details

        device = preds["aux"][list(preds["aux"].keys())[0]].device

        teacher_model = self._get_teacher_model(device)

        # Run teacher inference
        # gts is a list of views. Each view has "img" [B, 3, H, W]
        teacher_out = teacher_model(gts)

        # Visualize
        # self._visualize_batch(gts, preds, teacher_out)
        # exit()

        total_aux_loss = 0.0

        # Compute teacher depth loss for logging
        gt_pts3d_scale = None
        pred_pts3d_scale = None
        if "depth" in teacher_out:
            gt_depth, valid_mask_depth = self.get_depth_from_views(gts)
            gt_depth = gt_depth.to(device)
            valid_mask_depth = valid_mask_depth.to(device)

            teacher_depth = teacher_out["depth"]
            teacher_depth_conf = teacher_out.get("depth_conf", None)
            # Clone and detach teacher inference tensors so they are normal tensors
            if isinstance(teacher_depth, torch.Tensor):
                teacher_depth = teacher_depth.detach().clone().to(device=device, dtype=gt_depth.dtype)
            if isinstance(teacher_depth_conf, torch.Tensor):
                teacher_depth_conf = teacher_depth_conf.detach().clone().to(device=device, dtype=gt_depth.dtype)

            gt_depth_scale, gt_depth_has_values = _masked_reduce_with_stat(
                gt_depth,
                valid_mask_depth,
                self.scale_stat,
                return_has_values=True,
            )
            teacher_depth_scale, teacher_depth_has_values = _masked_reduce_with_stat(
                teacher_depth,
                valid_mask_depth,
                self.scale_stat,
                return_has_values=True,
            )
            _log_scale_detail(details, self_name, "gt_depth_scale_mean", gt_depth_scale.mean())
            _log_scale_detail(details, self_name, "gt_depth_scale_valid_ratio", gt_depth_has_values.float().mean())
            _log_scale_detail(details, self_name, "teacher_depth_scale_mean", teacher_depth_scale.mean())
            _log_scale_detail(
                details,
                self_name,
                "teacher_depth_scale_valid_ratio",
                teacher_depth_has_values.float().mean(),
            )
            _log_scale_detail(
                details,
                self_name,
                "teacher_over_gt_depth_scale_mean",
                (teacher_depth_scale / gt_depth_scale.clamp_min(1e-6)).mean(),
            )
            # print(
            #     f"[DEBUG][DA3DistillationLoss] Teacher depth scales {float(teacher_depth_scale.detach().mean()):.6f} GT depth scales {float(gt_depth_scale.detach().mean()):.6f}"
            # )
            if False:
                loss_depth_teacher = depth_loss(
                    teacher_depth.unsqueeze(-1),
                    teacher_depth_conf,
                    gt_depth,
                    valid_mask_depth,
                    gradient_loss="grad",
                    temporal_matching_loss=False,
                    all_mean=True,
                    valid_range=0.98,
                    normalize_pred=True,
                    normalize_gt=True,
                    normalize_using_first_view=False,
                    pred_pts3d_scale=teacher_depth_scale,
                    gt_pts3d_scale=gt_depth_scale,
                    depth_reweight=self.depth_reweight,
                    scale_stat=self.scale_stat,
                )
                teacher_loss_val = loss_depth_teacher["loss_conf"] + loss_depth_teacher["loss_grad"]
                details[f"{self_name}_teacher_depth_loss"] = float(teacher_loss_val.detach())

                gt_pts3d_scale = loss_depth_teacher.get("gt_pts3d_scale", None)
                pred_pts3d_scale = loss_depth_teacher.get("pred_pts3d_scale", None)

            gt_pts3d_scale = gt_depth_scale
            pred_pts3d_scale = teacher_depth_scale

            if "depth" in preds:
                student_depth = preds["depth"]
                if student_depth is not None:
                    student_depth = student_depth.to(device=device, dtype=gt_depth.dtype)
                    student_depth_scale, student_depth_has_values = _masked_reduce_with_stat(
                        student_depth,
                        valid_mask_depth,
                        self.scale_stat,
                        return_has_values=True,
                    )
                    _log_scale_detail(
                        details,
                        self_name,
                        "student_depth_scale_valid_ratio",
                        student_depth_has_values.float().mean(),
                    )

                    sky_mask = torch.stack([gt_view["sky_mask"] for gt_view in gts], dim=1)
                    sky_mask = sky_mask.to(device=device, dtype=torch.bool)

                    conf_mask = teacher_depth_conf > 2.0  # B,S,H,W

                    dataset_names, non_synth_mask = _get_non_synthetic_batch_mask(
                        gts,
                        gt_depth.shape[0],
                        device,
                        self.synthetic_dataset_tokens,
                    )
                    # print shapes
                    # print(f"sky_mask shape: {sky_mask.shape}")
                    # print(f"non_synth_mask shape: {non_synth_mask.shape}")
                    # print(f"conf_mask shape: {conf_mask.shape}")
                    # breakpoint()
                    valid_distill_mask = (~sky_mask) & non_synth_mask[:, None, None, None] & conf_mask

                    if valid_distill_mask.any():
                        depth_distill_loss_raw = depth_loss(
                            student_depth,
                            None,
                            teacher_depth,
                            valid_distill_mask,
                            gradient_loss="grad",
                            disable_conf=True,
                            temporal_matching_loss=False,
                            all_mean=True,
                            valid_range=1.0,
                            normalize_pred=True,
                            normalize_gt=True,
                            gt_pts3d_scale=teacher_depth_scale,
                            pred_pts3d_scale=student_depth_scale,
                            normalize_using_first_view=False,
                            depth_reweight=self.depth_reweight,
                            scale_stat=self.scale_stat,
                            use_log_depth_regression=self.use_log_depth_regression,
                        )
                        # depth_distill_loss_value = depth_distill_loss
                        depth_distill_loss_conf = depth_distill_loss_raw["loss_conf"]
                        depth_distill_loss_grad = depth_distill_loss_raw["loss_grad"]
                        depth_distill_loss = depth_distill_loss_conf + depth_distill_loss_grad
                        details[f"{self_name}_depth_distill_loss_conf"] = float(depth_distill_loss_conf.detach())
                        details[f"{self_name}_depth_distill_loss_grad"] = float(depth_distill_loss_grad.detach())
                        total_aux_loss += depth_distill_loss
                    else:
                        details[f"{self_name}_depth_distill_loss"] = 0.0

        if (
            "pose_enc_list" in teacher_out
            and teacher_out["pose_enc_list"]
            and gt_pts3d_scale is not None
            and pred_pts3d_scale is not None
        ):
            gt_extrinsics, gt_intrinsics, image_size_hw = self.get_camera_from_views(gts)
            gt_extrinsics = gt_extrinsics.to(device)
            gt_intrinsics = gt_intrinsics.to(device)
            # Convert pose_enc_list into detached clones to avoid inference tensors in autograd
            teacher_pose_enc_list = [
                (p.detach().clone().to(device=device, dtype=gt_extrinsics.dtype) if isinstance(p, torch.Tensor) else p)
                for p in teacher_out["pose_enc_list"]
            ]

            teacher_pose_final = teacher_pose_enc_list[-1]
            teacher_pose_scale_valid_mask = gt_depth_has_values & teacher_depth_has_values
            _log_scale_detail(
                details,
                self_name,
                "teacher_pose_scale_valid_ratio",
                teacher_pose_scale_valid_mask.float().mean(),
            )
            _log_scale_detail(
                details,
                self_name,
                "teacher_pose_scale_skipped_count",
                (~teacher_pose_scale_valid_mask).float().sum(),
            )
            teacher_pose_gt_scale = torch.where(
                teacher_pose_scale_valid_mask,
                gt_pts3d_scale,
                torch.ones_like(gt_pts3d_scale),
            )
            teacher_pose_pred_scale = torch.where(
                teacher_pose_scale_valid_mask,
                pred_pts3d_scale,
                torch.ones_like(pred_pts3d_scale),
            )
            gt_cam_t_norm = gt_extrinsics[..., :3, 3].norm(dim=-1)
            teacher_cam_t_norm = teacher_pose_final[..., :3].norm(dim=-1)
            valid_cam_mask = torch.ones_like(gt_cam_t_norm, dtype=torch.bool)
            gt_cam_scale = _masked_reduce_with_stat(gt_cam_t_norm, valid_cam_mask, self.scale_stat, eps=1e-6)
            teacher_cam_scale = _masked_reduce_with_stat(teacher_cam_t_norm, valid_cam_mask, self.scale_stat, eps=1e-6)
            _log_scale_detail(details, self_name, "gt_cam_scale_mean", gt_cam_scale.mean())
            _log_scale_detail(details, self_name, "teacher_cam_scale_mean", teacher_cam_scale.mean())
            _log_scale_detail(
                details,
                self_name,
                "teacher_over_gt_cam_scale_mean",
                (teacher_cam_scale / gt_cam_scale.clamp_min(1e-6)).mean(),
            )

            loss_camera_teacher = camera_loss(
                teacher_pose_enc_list,  # c2w
                gt_extrinsics,
                gt_intrinsics,
                image_size_hw,
                loss_type="l1",
                gt_pts3d_scale=teacher_pose_gt_scale,
                pred_pts3d_scale=teacher_pose_pred_scale,
                pose_encoding_type="relT_quaR_FoV",
                sample_mask=teacher_pose_scale_valid_mask,
            )

            with torch.no_grad():
                loss_camera_teacher_camscale = camera_loss(
                    teacher_pose_enc_list,
                    gt_extrinsics,
                    gt_intrinsics,
                    image_size_hw,
                    loss_type="l1",
                    gt_pts3d_scale=gt_cam_scale,
                    pred_pts3d_scale=teacher_cam_scale,
                    pose_encoding_type="relT_quaR_FoV",
                    sample_mask=teacher_pose_scale_valid_mask,
                )

            # print("DA3Distil teacher camera loss:", loss_camera_teacher)

            details[f"{self_name}_teacher_camera_loss"] = float(loss_camera_teacher["loss_camera"].detach())
            details[f"{self_name}_teacher_camera_loss_T"] = float(loss_camera_teacher["loss_T"].detach())
            details[f"{self_name}_teacher_camera_loss_R"] = float(loss_camera_teacher["loss_R"].detach())
            details[f"{self_name}_teacher_camera_loss_fl"] = float(loss_camera_teacher["loss_fl"].detach())
            details[f"{self_name}_teacher_camera_loss_camscale"] = float(
                loss_camera_teacher_camscale["loss_camera"].detach()
            )
        if self.aux_loss_weight > 0:
            teacher_aux = teacher_out["aux"]
            student_aux = preds["aux"]

            student_keys = sorted(student_aux.keys())
            teacher_keys = sorted(teacher_aux.keys())

            pairs = []
            if len(student_keys) == len(teacher_keys):
                pairs = list(zip(student_keys, teacher_keys))
            else:
                # Fallback: intersection
                common = sorted(list(set(student_keys) & set(teacher_keys)))
                pairs = [(k, k) for k in common]

            # Find the final cam layer key to only apply loss to it
            cam_keys = [p[0] for p in pairs if p[0].startswith("cam_layer_")]
            max_cam_keys = None
            if cam_keys:
                max_cam_keys = sorted(cam_keys, key=lambda x: int(x.split("_")[-1]), reverse=True)[:2]

            for s_key, t_key in pairs:
                # Only apply loss for the final cam layer if it's a cam_layer feature
                if s_key.startswith("cam_layer_") and s_key not in max_cam_keys:
                    continue

                s_feat = student_aux[s_key]
                t_feat = teacher_aux[t_key]
                if isinstance(t_feat, torch.Tensor):
                    t_feat = t_feat.detach().clone().to(dtype=s_feat.dtype, device=s_feat.device)
                # print(f"Computing DA3 distillation loss for layer {s_key}...")
                # print(f"  Student feature shape: {s_feat.shape}")
                # print(f"  Teacher feature shape: {t_feat.shape}")

                loss = F.mse_loss(s_feat, t_feat)
                details[f"{self_name}_{s_key}_loss"] = float(loss.detach())

                # downweight intermediate cam layer losses
                total_aux_loss += loss

                if self.cosine_loss_weight > 0:
                    if s_feat.ndim == 4:
                        dim = 1
                    else:
                        dim = -1
                    loss_cos = 1 - F.cosine_similarity(s_feat, t_feat, dim=dim).mean()
                    total_aux_loss += self.cosine_loss_weight * loss_cos
                    details[f"{self_name}_{s_key}_cos_loss"] = float(loss_cos.detach())

            scaled_loss = total_aux_loss * self.aux_loss_weight

            details[f"{self_name}_total_loss"] = float(scaled_loss.detach())
        else:
            scaled_loss = total_aux_loss
        return scaled_loss, details


class CombinedLoss(MultiLoss):
    def __init__(self, losses: List[MultiLoss], weights: List[float] = None):
        super().__init__()
        self.losses = nn.ModuleList(losses)
        self.weights = weights if weights else [1.0] * len(losses)

    def compute_loss(self, *args, **kwargs):
        total_loss = 0
        details = {}
        for i, loss in enumerate(self.losses):
            if self.weights[i] == 0:
                with torch.no_grad():
                    loss_value, loss_details = loss(*args, **kwargs)
            else:
                loss_value, loss_details = loss(*args, **kwargs)
            total_loss += loss_value * self.weights[i]
            details.update(loss_details)
        return total_loss, details

    def get_name(self):
        return "CombinedLoss"
