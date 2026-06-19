# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


import torch
import torch.nn.functional as F
from math import ceil, floor

from R3.training.utils.geometry import inv
from R3.training.loss.pose_utils import (
    _pairwise_relative_pose_from_absolute_pose_enc,
)
from R3.utils.pose_enc import (
    extri_intri_to_pose_encoding,
)
from depth_anything_3.utils.geometry import (
    quat_to_mat,
)


def _resolve_rel_camera_confidences(pred_rel_conf, pred_rel_conf_t, pred_rel_conf_r):
    """Resolve whether rel-camera supervision should use shared or split confidences."""
    if pred_rel_conf_t is not None and pred_rel_conf_r is not None:
        return pred_rel_conf_t, pred_rel_conf_r, True

    fallback_conf = pred_rel_conf
    if fallback_conf is None:
        fallback_conf = pred_rel_conf_r if pred_rel_conf_r is not None else pred_rel_conf_t
    if fallback_conf is None:
        raise ValueError("Relative camera loss requires either shared or split confidence predictions.")

    return fallback_conf, fallback_conf, False


def check_and_fix_inf_nan(loss_tensor, loss_name, hard_max=100):
    """
    Checks if 'loss_tensor' contains inf or nan. If it does, replace those
    values with zero and print the name of the loss tensor.

    Args:
        loss_tensor (torch.Tensor): The loss tensor to check.
        loss_name (str): Name of the loss (for diagnostic prints).

    Returns:
        torch.Tensor: The checked and fixed loss tensor, with inf/nan replaced by 0.
    """

    if torch.isnan(loss_tensor).any() or torch.isinf(loss_tensor).any():
        for _ in range(10):
            print(f"{loss_name} has inf or nan. Setting those values to 0.")
        loss_tensor = torch.where(
            torch.isnan(loss_tensor) | torch.isinf(loss_tensor),
            torch.tensor(0.0, device=loss_tensor.device),
            loss_tensor,
        )

    loss_tensor = torch.clamp(loss_tensor, min=-hard_max, max=hard_max)

    return loss_tensor


def camera_loss(
    pred_pose_enc_list,
    gt_extrinsic,
    gt_intrinsic,
    image_size_hw,
    gt_pts3d_scale,
    pred_pts3d_scale,
    loss_type="l1",
    gamma=0.6,
    pose_encoding_type="relT_quaR_FoV",
    weight_T=1.0,
    weight_R=1.0,
    weight_fl=0.5,
    frame_num=-100,
    sample_mask=None,
):
    num_predictions = len(pred_pose_enc_list)

    # Convention in this training pipeline:
    # - dataset `gt_extrinsic` is cam2world (c2w),
    # - pose encoding supervision here uses the anchor-aligned convention below.
    anchor_camera_inv = inv(gt_extrinsic[:, 0:1, :, :])
    # anchor_camera_inv: world2cam (w2c) of anchor view.
    # gt_extrinsic_aligned: anchor-relative camera transform in the same legacy
    # convention used by this code path for pose encoding supervision.
    gt_extrinsic_aligned = inv(anchor_camera_inv @ gt_extrinsic)
    gt_pose_encoding = extri_intri_to_pose_encoding(
        gt_extrinsic_aligned,
        gt_intrinsic,
        image_size_hw,
        pose_encoding_type=pose_encoding_type,
        gt_pts3d_scale=gt_pts3d_scale,
    )

    if sample_mask is None:
        sample_mask = torch.ones(gt_pose_encoding.shape[0], dtype=torch.bool, device=gt_pose_encoding.device)

    loss_T = loss_R = loss_fl = 0

    for i in range(num_predictions):
        # i_weight = gamma ** (num_predictions - i - 1)
        i_weight = 1

        cur_pred_pose_enc = pred_pose_enc_list[i]  # B, S, 9
        cur_pred_pose_enc = torch.cat(
            [
                cur_pred_pose_enc[:, :, :3] / pred_pts3d_scale.view(-1, 1, 1),
                cur_pred_pose_enc[:, :, 3:],
            ],
            dim=2,
        )

        if frame_num > 0:
            loss_T_i, loss_R_i, loss_fl_i = camera_loss_single(
                cur_pred_pose_enc[:, :frame_num].clone(),
                gt_pose_encoding[:, :frame_num].clone(),
                loss_type=loss_type,
                sample_mask=sample_mask,
            )
        else:
            loss_T_i, loss_R_i, loss_fl_i = camera_loss_single(
                cur_pred_pose_enc.clone(),
                gt_pose_encoding.clone(),
                loss_type=loss_type,
                sample_mask=sample_mask,
            )

        loss_T += loss_T_i * i_weight
        loss_R += loss_R_i * i_weight
        loss_fl += loss_fl_i * i_weight

    loss_T = loss_T / num_predictions
    loss_R = loss_R / num_predictions
    loss_fl = loss_fl / num_predictions
    loss_camera = loss_T * weight_T + loss_R * weight_R + loss_fl * weight_fl

    loss_dict = {
        "loss_camera": loss_camera,
        "loss_T": loss_T,
        "loss_R": loss_R,
        "loss_fl": loss_fl,
    }

    return loss_dict


def camera_loss_single(cur_pred_pose_enc, gt_pose_encoding, loss_type="l1", sample_mask=None):
    # Zero skipped samples while preserving the original batch-mean reduction.
    if sample_mask is None:
        sample_weight = torch.ones(
            cur_pred_pose_enc.shape[0], dtype=cur_pred_pose_enc.dtype, device=cur_pred_pose_enc.device
        )
    else:
        sample_weight = sample_mask.to(dtype=cur_pred_pose_enc.dtype, device=cur_pred_pose_enc.device)

    if loss_type == "l1":
        loss_T = (cur_pred_pose_enc[..., :3] - gt_pose_encoding[..., :3]).abs().mean(dim=(1, 2))
        loss_R = (cur_pred_pose_enc[..., 3:7] - gt_pose_encoding[..., 3:7]).abs().mean(dim=(1, 2))
        loss_fl = (cur_pred_pose_enc[..., 7:] - gt_pose_encoding[..., 7:]).abs().mean(dim=(1, 2))
    elif loss_type == "l2":
        loss_T = (cur_pred_pose_enc[..., :3] - gt_pose_encoding[..., :3]).norm(dim=-1).mean(dim=1)
        loss_R = (cur_pred_pose_enc[..., 3:7] - gt_pose_encoding[..., 3:7]).norm(dim=-1).mean(dim=1)
        loss_fl = (cur_pred_pose_enc[..., 7:] - gt_pose_encoding[..., 7:]).norm(dim=-1).mean(dim=1)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")

    loss_T = check_and_fix_inf_nan(loss_T, "loss_T")
    loss_R = check_and_fix_inf_nan(loss_R, "loss_R")
    loss_fl = check_and_fix_inf_nan(loss_fl, "loss_fl")

    loss_T = loss_T.clamp(max=100)  # TODO: remove this
    loss_T = (loss_T * sample_weight).mean()
    loss_R = (loss_R * sample_weight).mean()
    loss_fl = (loss_fl * sample_weight).mean()

    return loss_T, loss_R, loss_fl


def camera_loss_pts3d(
    pred_pose_enc_list,
    gt_pts3d_local,
    valid_mask_local,
    gt_extrinsic,
    gt_intrinsic,
    image_size_hw,
    gt_pts3d_scale,
    pred_pts3d_scale,
    num_samples=4096,
    weight_pts3d=1.0,
    sample_mask=None,
):
    """
    Camera loss based on 3D point cloud deviation.
    Transforms local GT points using predicted and GT poses, then measures L2 distance.
    """
    num_predictions = len(pred_pose_enc_list)
    B, S, H, W, _ = gt_pts3d_local.shape

    if sample_mask is None:
        sample_weight = torch.ones(B, dtype=gt_pts3d_local.dtype, device=gt_pts3d_local.device)
    else:
        sample_weight = sample_mask.to(dtype=gt_pts3d_local.dtype, device=gt_pts3d_local.device)

    # Align GT extrinsics to anchor view (first view).
    # Input GT is c2w from dataset.
    anchor_camera_inv = inv(gt_extrinsic[:, 0:1, :, :])
    # anchor_camera_inv: w2c(anchor), gt_extrinsic_aligned follows the same
    # anchor-relative convention used for camera supervision in this project.
    gt_extrinsic_aligned = inv(anchor_camera_inv @ gt_extrinsic)

    gt_pose_encoding = extri_intri_to_pose_encoding(
        gt_extrinsic_aligned,
        gt_intrinsic,
        image_size_hw,
        pose_encoding_type="relT_quaR_FoV",
        gt_pts3d_scale=gt_pts3d_scale,
    )

    # Normalize local points by GT scale to match normalized translation
    gt_pts3d_local_norm = gt_pts3d_local / gt_pts3d_scale.view(-1, 1, 1, 1, 1)

    local_dist = gt_pts3d_local_norm.norm(dim=-1)  # B, S, H, W
    inv_dist_weight = 1.0 / (local_dist + 1e-3)
    # Downsample points for efficiency
    pts_flat = gt_pts3d_local_norm.reshape(B, S, -1, 3)
    mask_flat = valid_mask_local.reshape(B, S, -1)
    weight_flat = inv_dist_weight.reshape(B, S, -1)
    # Use a fixed stride for downsampling
    # stride = max(1, (H * W) // num_samples)
    stride = 2
    sampled_pts = pts_flat[:, :, ::stride, :]
    sampled_mask = mask_flat[:, :, ::stride]
    sampled_dist_weight = weight_flat[:, :, ::stride]
    final_weight = sampled_mask * sampled_dist_weight

    # GT pose terms interpreted as world2cam-like representation in this loss.
    gt_T_w2c = gt_pose_encoding[:, :, :3]
    gt_quat_w2c = gt_pose_encoding[:, :, 3:7]
    gt_R_w2c = quat_to_mat(gt_quat_w2c)

    # Invert GT pose to get c2w-style transform (camera i -> anchor camera 0).
    # M_inv = [R^T | -R^T @ t]
    gt_R_c2w = gt_R_w2c.transpose(-1, -2)
    gt_T_c2w = -torch.einsum("bsij, bsj -> bsi", gt_R_c2w, gt_T_w2c)

    # Target position in anchor frame (camera-0 frame).
    P_gt = torch.einsum("bsij, bsnj -> bsni", gt_R_c2w, sampled_pts) + gt_T_c2w.unsqueeze(2)

    loss_pts3d = 0
    for i in range(num_predictions):
        cur_pred_pose_enc = pred_pose_enc_list[i]
        # Predicted translation in the same normalized/world2cam-like convention.
        cur_pred_T_w2c = cur_pred_pose_enc[:, :, :3] / pred_pts3d_scale.view(-1, 1, 1)
        cur_pred_quat_w2c = cur_pred_pose_enc[:, :, 3:7]
        cur_pred_R_w2c = quat_to_mat(cur_pred_quat_w2c)

        # Invert predicted pose to get c2w-style transform (camera i -> anchor).
        cur_pred_R_c2w = cur_pred_R_w2c.transpose(-1, -2)
        cur_pred_T_c2w = -torch.einsum("bsij, bsj -> bsi", cur_pred_R_c2w, cur_pred_T_w2c)

        # Predicted position in anchor frame.
        P_pred = torch.einsum("bsij, bsnj -> bsni", cur_pred_R_c2w, sampled_pts) + cur_pred_T_c2w.unsqueeze(2)

        # Measure Deviation: L2 norm
        diff = (P_pred - P_gt).norm(dim=-1)  # B, S, N

        # Apply mask and compute a batch mean with explicit zeros for skipped samples.
        per_sample_weight = final_weight.sum(dim=(1, 2)) + 1e-6
        per_sample_loss = (diff * final_weight).sum(dim=(1, 2)) / per_sample_weight
        curr_loss = (per_sample_loss * sample_weight).mean()
        loss_pts3d += curr_loss

    loss_pts3d = loss_pts3d / num_predictions

    return {"loss_camera_pts3d": loss_pts3d * weight_pts3d}


def rel_camera_loss(
    pred_rel_pose_enc_list,
    pred_rel_conf_list,
    pred_rel_mask_list,
    gt_extrinsic,
    gt_intrinsic,
    image_size_hw,
    gt_pts3d_scale,
    pred_pts3d_scale,
    loss_type="l1",
    weight_T=1.0,
    weight_R=1.0,
    weight_fl=0.5,
    use_conf_weight=True,
    conf_reg_weight=0.2,
    local_pair_weight=0.0,
    local_pair_decay=0.1,
    is_video=None,
    sample_mask=None,
    pred_rel_conf_t_list=None,
    pred_rel_conf_r_list=None,

    normalize_translation=False,
    translation_norm_min=1e-2,
    translation_err_clip=10,
):
    """Compute confidence-weighted pairwise relative camera loss.

    This loss supervises all valid pairwise relative predictions (i, j). It includes
    translation, quaternion, and FoV terms, and an extra -alpha * log(c) confidence
    regularizer. Confidence is predicted via Softplus to remain strictly positive
    and unbounded above.

    Args:
        local_pair_weight:
            Extra weight for nearby pairs. 0.0 disables distance weighting.
            The total per-pair weight is:
                1 + local_pair_weight * exp(-local_pair_decay * |j-i|)

        local_pair_decay:
            Controls how fast the extra weight decays with frame distance.

        is_video:
            If False, local_pair_weight is forced to 0 because non-video sequences
            have no meaningful frame ordering. None means caller didn't specify;
            weight is applied.

        normalize_translation:
            If True, normalize translation error by the GT relative translation
            baseline norm ||t_ij||. This makes the translation loss closer to a
            relative translation error, instead of raw absolute translation error.

            This helps avoid nearby camera pairs having artificially small
            translation losses simply because their GT baseline is small.

        translation_norm_min:
            Minimum denominator for translation normalization. This prevents
            tiny-baseline or static pairs from exploding after normalization.

        translation_err_clip:
            Optional max clamp for normalized translation error. For example,
            translation_err_clip=10.0 can prevent tiny-baseline pairs from
            dominating the loss. None disables clipping.
    """
    num_predictions = len(pred_rel_pose_enc_list)

    # GT input is c2w (dataset convention).
    anchor_camera_inv = inv(gt_extrinsic[:, 0:1, :, :])

    # Anchor-relative transform in this training code's legacy supervision convention.
    gt_extrinsic_aligned = inv(anchor_camera_inv @ gt_extrinsic)
    gt_pose_encoding = extri_intri_to_pose_encoding(
        gt_extrinsic_aligned,
        gt_intrinsic,
        image_size_hw,
        pose_encoding_type="relT_quaR_FoV",
        gt_pts3d_scale=gt_pts3d_scale,
    )
    gt_rel_pose_enc = _pairwise_relative_pose_from_absolute_pose_enc(gt_pose_encoding)

    if sample_mask is None:
        sample_weight = torch.ones(
            gt_pose_encoding.shape[0],
            dtype=gt_pose_encoding.dtype,
            device=gt_pose_encoding.device,
        )
    else:
        sample_weight = sample_mask.to(
            dtype=gt_pose_encoding.dtype,
            device=gt_pose_encoding.device,
        )

    loss_T = gt_pose_encoding.new_tensor(0.0)
    loss_R = gt_pose_encoding.new_tensor(0.0)
    loss_fl = gt_pose_encoding.new_tensor(0.0)
    loss_conf_reg = gt_pose_encoding.new_tensor(0.0)
    mean_valid_conf_acc = gt_pose_encoding.new_tensor(0.0)

    loss_conf_reg_t = gt_pose_encoding.new_tensor(0.0)
    loss_conf_reg_r = gt_pose_encoding.new_tensor(0.0)
    mean_valid_conf_t_acc = gt_pose_encoding.new_tensor(0.0)
    mean_valid_conf_r_acc = gt_pose_encoding.new_tensor(0.0)
    uses_split_confidence = False

    if pred_rel_conf_t_list is not None and len(pred_rel_conf_t_list) != num_predictions:
        raise ValueError("pred_rel_conf_t_list must match pred_rel_pose_enc_list length.")
    if pred_rel_conf_r_list is not None and len(pred_rel_conf_r_list) != num_predictions:
        raise ValueError("pred_rel_conf_r_list must match pred_rel_pose_enc_list length.")

    for pred_idx in range(num_predictions):
        pred_rel_pose_enc = pred_rel_pose_enc_list[pred_idx]
        pred_rel_conf = pred_rel_conf_list[pred_idx] if pred_rel_conf_list is not None else None
        pred_rel_mask = pred_rel_mask_list[pred_idx]
        pred_rel_conf_t = pred_rel_conf_t_list[pred_idx] if pred_rel_conf_t_list is not None else None
        pred_rel_conf_r = pred_rel_conf_r_list[pred_idx] if pred_rel_conf_r_list is not None else None

        conf_t_logits, conf_r_logits, current_uses_split = _resolve_rel_camera_confidences(
            pred_rel_conf,
            pred_rel_conf_t,
            pred_rel_conf_r,
        )
        uses_split_confidence = uses_split_confidence or current_uses_split

        cur_pred_rel = torch.cat(
            [
                pred_rel_pose_enc[..., :3] / pred_pts3d_scale.view(-1, 1, 1, 1),
                pred_rel_pose_enc[..., 3:],
            ],
            dim=-1,
        )

        pred_t = cur_pred_rel[..., :3]
        gt_t = gt_rel_pose_enc[..., :3]
        t_diff = pred_t - gt_t

        if normalize_translation:
            # Shape: [B, S, S]
            #
            # Use GT baseline as denominator:
            #   err_t = ||pred_t - gt_t|| / max(||gt_t||, translation_norm_min)
            #
            # This turns absolute translation error into relative translation error.
            t_denom = gt_t.norm(dim=-1).clamp_min(translation_norm_min)
        else:
            t_denom = None

        if loss_type == "l1":
            err_t = t_diff.abs().mean(dim=-1)

            if normalize_translation:
                err_t = err_t / t_denom

            diff_q_1 = (cur_pred_rel[..., 3:7] - gt_rel_pose_enc[..., 3:7]).abs().mean(dim=-1)
            diff_q_2 = (cur_pred_rel[..., 3:7] + gt_rel_pose_enc[..., 3:7]).abs().mean(dim=-1)
            err_r = torch.minimum(diff_q_1, diff_q_2)

            err_fl = (cur_pred_rel[..., 7:9] - gt_rel_pose_enc[..., 7:9]).abs().mean(dim=-1)

        elif loss_type == "l2":
            err_t = t_diff.norm(dim=-1)

            if normalize_translation:
                err_t = err_t / t_denom

            diff_q_1 = (cur_pred_rel[..., 3:7] - gt_rel_pose_enc[..., 3:7]).norm(dim=-1)
            diff_q_2 = (cur_pred_rel[..., 3:7] + gt_rel_pose_enc[..., 3:7]).norm(dim=-1)
            err_r = torch.minimum(diff_q_1, diff_q_2)

            err_fl = (cur_pred_rel[..., 7:9] - gt_rel_pose_enc[..., 7:9]).norm(dim=-1)

        else:
            raise ValueError(f"Unknown loss type: {loss_type}")

        if translation_err_clip is not None:
            err_t = err_t.clamp(max=translation_err_clip)

        valid_mask = pred_rel_mask.bool()
        valid_mask_f = valid_mask.float()

        if use_conf_weight:
            c_t = torch.nn.functional.softplus(conf_t_logits) + 1
            c_r = torch.nn.functional.softplus(conf_r_logits) + 1
            log_c_t = torch.log(c_t + 1e-6)
            log_c_r = torch.log(c_r + 1e-6)
        else:
            c_t = torch.ones_like(conf_t_logits)
            c_r = torch.ones_like(conf_r_logits)
            log_c_t = torch.zeros_like(conf_t_logits)
            log_c_r = torch.zeros_like(conf_r_logits)

        # Build distance-based weight:
        #   1 + effective_local_weight * exp(-decay * |j-i|)
        #
        # Shape [S, S], broadcast over batch. Weight is disabled for non-video
        # sequences since index distance is meaningless when frames are shuffled.
        effective_local_weight = local_pair_weight if is_video is not False else 0.0

        if effective_local_weight > 0:
            seq_len = conf_t_logits.shape[-1]
            idx = torch.arange(
                seq_len,
                device=conf_t_logits.device,
                dtype=conf_t_logits.dtype,
            )
            dist = (idx.unsqueeze(0) - idx.unsqueeze(1)).abs()  # [S, S]
            dist_w = 1.0 + effective_local_weight * torch.exp(-local_pair_decay * dist)
        else:
            dist_w = 1.0

        # Normalize by the number of valid items per sample so skipped samples contribute zero.
        valid_count = valid_mask_f.sum(dim=(1, 2)) + 1e-6

        loss_T += (
            ((err_t * c_t * dist_w * valid_mask_f).sum(dim=(1, 2)) / valid_count)
            * sample_weight
        ).mean()

        loss_R += (
            ((err_r * c_r * dist_w * valid_mask_f).sum(dim=(1, 2)) / valid_count)
            * sample_weight
        ).mean()

        fl_weight = dist_w if current_uses_split else c_t * dist_w

        loss_fl += (
            ((err_fl * fl_weight * valid_mask_f).sum(dim=(1, 2)) / valid_count)
            * sample_weight
        ).mean()

        loss_conf_reg_t -= (
            ((log_c_t * dist_w * valid_mask_f).sum(dim=(1, 2)) / valid_count)
            * sample_weight
        ).mean()

        loss_conf_reg_r -= (
            ((log_c_r * dist_w * valid_mask_f).sum(dim=(1, 2)) / valid_count)
            * sample_weight
        ).mean()

        mean_valid_conf_t = (c_t * valid_mask_f).sum(dim=(1, 2)) / valid_count
        mean_valid_conf_r = (c_r * valid_mask_f).sum(dim=(1, 2)) / valid_count

        mean_valid_conf_t_acc += (mean_valid_conf_t * sample_weight).mean()
        mean_valid_conf_r_acc += (mean_valid_conf_r * sample_weight).mean()

    # Average across prediction lists.
    divisor = max(num_predictions, 1)

    loss_T = loss_T / divisor
    loss_R = loss_R / divisor
    loss_fl = loss_fl / divisor

    loss_conf_reg_t = loss_conf_reg_t / divisor
    loss_conf_reg_r = loss_conf_reg_r / divisor

    mean_valid_conf_t_acc = mean_valid_conf_t_acc / divisor
    mean_valid_conf_r_acc = mean_valid_conf_r_acc / divisor

    if uses_split_confidence:
        loss_conf_reg = loss_conf_reg_t + loss_conf_reg_r
        mean_valid_conf_acc = 0.5 * (mean_valid_conf_t_acc + mean_valid_conf_r_acc)
    else:
        loss_conf_reg = loss_conf_reg_t
        mean_valid_conf_acc = mean_valid_conf_t_acc

    # Combine losses:
    #   c * L_total - alpha * log(c)
    loss_camera_rel = loss_T * weight_T + loss_R * weight_R + loss_fl * weight_fl
    loss_camera_rel = loss_camera_rel + conf_reg_weight * loss_conf_reg

    return {
        "loss_rel_camera": loss_camera_rel,
        "loss_rel_T": loss_T,
        "loss_rel_R": loss_R,
        "loss_rel_fl": loss_fl,
        "loss_rel_conf_reg": loss_conf_reg,
        "loss_rel_conf_mean": mean_valid_conf_acc,
        "loss_rel_conf_reg_t": loss_conf_reg_t,
        "loss_rel_conf_reg_r": loss_conf_reg_r,
        "loss_rel_conf_mean_t": mean_valid_conf_t_acc,
        "loss_rel_conf_mean_r": mean_valid_conf_r_acc,
        "uses_split_confidence": uses_split_confidence,
    }

def normalize_pointcloud(
    pts3d,
    valid_mask,
    normalize_using_first_view,
    eps=1e-3,
    scale_stat="median",
):
    """
    pts3d: B, S, H, W, 3
    valid_mask: B, S, H, W
    """
    if normalize_using_first_view:
        dist = pts3d[:, 0:1, ...].norm(dim=-1)
        valid_mask = valid_mask[:, 0:1, ...]
    else:
        dist = pts3d.norm(dim=-1)

    scales = []
    for b_idx in range(dist.shape[0]):
        curr_dist = dist[b_idx][valid_mask[b_idx]]
        if curr_dist.numel() == 0:
            curr_scale = dist.new_tensor(eps)
        elif scale_stat == "median":
            curr_scale = torch.median(curr_dist)
        elif scale_stat == "mean":
            curr_scale = torch.mean(curr_dist)
        else:
            raise ValueError(f"Unsupported {scale_stat=}, expected 'median' or 'mean'")
        scales.append(curr_scale)
    avg_scale = torch.stack(scales, dim=0).clamp(min=eps, max=1e3)

    pts3d = pts3d / avg_scale.view(-1, 1, 1, 1, 1)
    return pts3d, avg_scale


def depth_loss(
    depth,
    depth_conf,
    gt_depth,
    valid_mask,
    gamma=1.0,
    alpha=0.2,
    loss_type="conf",
    predict_disparity=False,
    affine_inv=False,
    gradient_loss=None,
    valid_range=-1,
    disable_conf=False,
    all_mean=False,
    normalize_gt=False,
    normalize_pred=False,
    normalize_using_first_view=False,
    normalize_with_metric_mask=False,
    is_metric_mask=None,
    gt_pts3d_scale=None,
    pred_pts3d_scale=None,
    depth_reweight=False,
    scale_stat="median",
    use_log_depth_regression=False,
    log_depth_eps=1e-3,
    **kwargs,
):
    gt_depth = gt_depth[..., None]
    # take log +0.1 for both depth and gt_depth to stabilize training, since depth can be very large and cause inf/nan loss.
    # depth = torch.log(depth + 0.1)
    # gt_depth = torch.log(gt_depth + 0.1)

    if loss_type == "conf":
        conf_loss_dict = conf_loss(
            depth,
            depth_conf,
            gt_depth,
            valid_mask,
            batch=None,
            normalize_pred=normalize_pred,
            normalize_gt=normalize_gt,
            gamma=gamma,
            alpha=alpha,
            affine_inv=affine_inv,
            gradient_loss=gradient_loss,
            valid_range=valid_range,
            postfix="",
            disable_conf=disable_conf,
            all_mean=all_mean,
            normalize_using_first_view=normalize_using_first_view,
            normalize_with_metric_mask=normalize_with_metric_mask,
            is_metric_mask=is_metric_mask,
            gt_pts3d_scale=gt_pts3d_scale,
            pred_pts3d_scale=pred_pts3d_scale,
            depth_reweight=depth_reweight,
            scale_stat=scale_stat,
            use_log_depth_regression=use_log_depth_regression,
            log_depth_eps=log_depth_eps,
        )
    else:
        raise ValueError(f"Invalid loss type: {loss_type}")

    return conf_loss_dict


def point_loss(
    pts3d,
    pts3d_conf,
    gt_pts3d,
    valid_mask,
    normalize_pred=True,
    normalize_gt=False,
    gamma=1.0,
    alpha=0.2,
    affine_inv=False,
    gradient_loss=None,
    valid_range=-1,
    camera_centric_reg=-1,
    disable_conf=False,
    all_mean=False,
    conf_loss_type="v1",
    gt_pts3d_scale=None,
    temporal_matching_loss=False,
    normalize_using_first_view=False,
    normalize_with_metric_mask=False,
    is_metric_mask=None,
    depth_reweight=False,
    scale_stat="median",
    **kwargs,
):
    """
    pts3d: B, S, H, W, 3
    pts3d_conf: B, S, H, W
    gt_pts3d: B, S, H, W, 3
    valid_mask: B, S, H, W
    """
    if conf_loss_type == "v1":
        conf_loss_fn = conf_loss
    else:
        raise ValueError(f"Invalid conf loss type: {conf_loss_type}")

    conf_loss_dict = conf_loss_fn(
        pts3d,
        pts3d_conf,
        gt_pts3d,
        valid_mask,
        batch=None,
        normalize_pred=normalize_pred,
        normalize_gt=normalize_gt,
        gamma=gamma,
        alpha=alpha,
        affine_inv=affine_inv,
        gradient_loss=gradient_loss,
        valid_range=valid_range,
        camera_centric_reg=camera_centric_reg,
        disable_conf=disable_conf,
        all_mean=all_mean,
        gt_pts3d_scale=gt_pts3d_scale,
        temporal_matching_loss=temporal_matching_loss,
        normalize_using_first_view=normalize_using_first_view,
        normalize_with_metric_mask=normalize_with_metric_mask,
        is_metric_mask=is_metric_mask,
        depth_reweight=depth_reweight,
        scale_stat=scale_stat,
    )

    return conf_loss_dict


def filter_by_quantile(loss_tensor, valid_range, min_elements=1000, hard_max=100):
    """
    Filters a loss tensor by keeping only values below a certain quantile threshold.
    Also clamps individual values to hard_max.

    Args:
        loss_tensor: Tensor containing loss values
        valid_range: Float between 0 and 1 indicating the quantile threshold
        min_elements: Minimum number of elements required to apply filtering
        hard_max: Maximum allowed value for any individual loss

    Returns:
        Filtered and clamped loss tensor
    """
    if loss_tensor.numel() <= 1000:
        # too small, just return
        return loss_tensor

    # Randomly sample if tensor is too large
    if loss_tensor.numel() > 100000000:
        # Flatten and randomly select 1M elements
        indices = torch.randperm(loss_tensor.numel(), device=loss_tensor.device)[:1_000_000]
        loss_tensor = loss_tensor.view(-1)[indices]

    # First clamp individual values
    loss_tensor = loss_tensor.clamp(max=hard_max)

    quantile_thresh = torch_quantile(loss_tensor.detach(), valid_range)
    quantile_thresh = min(quantile_thresh, hard_max)

    # Apply quantile filtering if enough elements remain
    quantile_mask = loss_tensor < quantile_thresh
    if quantile_mask.sum() > min_elements:
        return loss_tensor[quantile_mask]
    return loss_tensor


def conf_loss(
    pts3d,
    pts3d_conf,
    gt_pts3d,
    valid_mask,
    batch,
    normalize_gt=False,
    normalize_pred=True,
    gamma=1.0,
    alpha=0.2,
    affine_inv=False,
    gradient_loss=None,
    valid_range=-1,
    camera_centric_reg=-1,
    disable_conf=False,
    all_mean=False,
    postfix="",
    gt_pts3d_scale=None,
    temporal_matching_loss=False,
    normalize_using_first_view=False,
    normalize_with_metric_mask=False,
    is_metric_mask=None,
    pred_pts3d_scale=None,
    depth_reweight=False,
    scale_stat="median",
    use_log_depth_regression=False,
    log_depth_eps=1e-3,
):
    # normalize
    if gt_pts3d_scale is not None and pred_pts3d_scale is not None:
        if normalize_gt:
            gt_pts3d = gt_pts3d / gt_pts3d_scale.view(-1, 1, 1, 1, 1)
        if normalize_pred:
            pts3d = pts3d / pred_pts3d_scale.view(-1, 1, 1, 1, 1)
    else:
        raise ValueError("gt_pts3d_scale and pred_pts3d_scale must be provided for normalization")

    if affine_inv:
        raise NotImplementedError()
        # scale, shift = closed_form_scale_and_shift(pts3d, gt_pts3d, valid_mask)
        # pts3d = pts3d * scale + shift

    regression_pts3d = pts3d
    regression_gt_pts3d = gt_pts3d
    if use_log_depth_regression:
        if pts3d.shape[-1] != 1 or gt_pts3d.shape[-1] != 1:
            raise ValueError("Log-depth regression is only supported for scalar depth supervision")
        regression_pts3d = _log_depth_regression_tensor(pts3d, valid_mask, log_depth_eps, "pred_depth")
        regression_gt_pts3d = _log_depth_regression_tensor(gt_pts3d, valid_mask, log_depth_eps, "gt_depth")

    (
        loss_reg_first_frame,
        loss_reg_other_frames,
        loss_grad_first_frame,
        loss_grad_other_frames,
        loss_temporal_matching,
    ) = reg_loss(
        pts3d,
        gt_pts3d,
        valid_mask,
        gradient_loss=gradient_loss,
        temporal_matching_loss=temporal_matching_loss,
        depth_reweight=depth_reweight,
        regression_pts3d=regression_pts3d,
        regression_gt_pts3d=regression_gt_pts3d,
    )

    if disable_conf:
        conf_loss_first_frame = gamma * loss_reg_first_frame
        conf_loss_other_frames = gamma * loss_reg_other_frames
    else:
        first_frame_conf = pts3d_conf[:, 0:1, ...]
        other_frames_conf = pts3d_conf[:, 1:, ...]
        first_frame_mask = valid_mask[:, 0:1, ...]
        other_frames_mask = valid_mask[:, 1:, ...]

        conf_loss_first_frame = gamma * loss_reg_first_frame * first_frame_conf[first_frame_mask] - alpha * torch.log(
            first_frame_conf[first_frame_mask]
        )
        conf_loss_other_frames = gamma * loss_reg_other_frames * other_frames_conf[
            other_frames_mask
        ] - alpha * torch.log(other_frames_conf[other_frames_mask])

    if valid_range > 0:
        conf_loss_first_frame = filter_by_quantile(conf_loss_first_frame, valid_range)
        conf_loss_other_frames = filter_by_quantile(conf_loss_other_frames, valid_range)

    conf_loss_first_frame = check_and_fix_inf_nan(conf_loss_first_frame, f"conf_loss_first_frame{postfix}")
    conf_loss_other_frames = check_and_fix_inf_nan(conf_loss_other_frames, f"conf_loss_other_frames{postfix}")

    if all_mean and conf_loss_first_frame.numel() > 0 and conf_loss_other_frames.numel() > 0:
        all_conf_loss = torch.cat([conf_loss_first_frame, conf_loss_other_frames])
        conf_loss = all_conf_loss.mean() if all_conf_loss.numel() > 0 else 0

        # for logging only
        conf_loss_first_frame = conf_loss_first_frame.mean() if conf_loss_first_frame.numel() > 0 else 0
        conf_loss_other_frames = conf_loss_other_frames.mean() if conf_loss_other_frames.numel() > 0 else 0
    else:
        conf_loss_first_frame = conf_loss_first_frame.mean() if conf_loss_first_frame.numel() > 0 else 0
        conf_loss_other_frames = conf_loss_other_frames.mean() if conf_loss_other_frames.numel() > 0 else 0

        conf_loss = conf_loss_first_frame + conf_loss_other_frames

    # Verified that the loss is the same

    loss_dict = {
        f"loss_conf{postfix}": conf_loss,
        f"loss_reg1{postfix}": (loss_reg_first_frame.detach().mean() if loss_reg_first_frame.numel() > 0 else 0),
        f"loss_reg2{postfix}": (loss_reg_other_frames.detach().mean() if loss_reg_other_frames.numel() > 0 else 0),
        f"loss_conf1{postfix}": conf_loss_first_frame,
        f"loss_conf2{postfix}": conf_loss_other_frames,
    }

    # loss_grad_first_frame and loss_grad_other_frames are already meaned
    loss_grad = loss_grad_first_frame + loss_grad_other_frames
    loss_dict[f"loss_grad1{postfix}"] = loss_grad_first_frame
    loss_dict[f"loss_grad2{postfix}"] = loss_grad_other_frames
    loss_dict[f"loss_grad{postfix}"] = loss_grad

    if temporal_matching_loss:
        loss_dict[f"loss_temporal_matching{postfix}"] = loss_temporal_matching
    else:
        loss_dict[f"loss_temporal_matching{postfix}"] = 0

    loss_dict[f"gt_pts3d_scale{postfix}"] = gt_pts3d_scale
    loss_dict[f"pred_pts3d_scale{postfix}"] = pred_pts3d_scale

    return loss_dict


def _log_depth_regression_tensor(values, valid_mask, eps, tensor_name):
    # Validate positive depth values before applying log-space regression.
    expanded_mask = valid_mask[..., None].expand_as(values)
    valid_values = values[expanded_mask]
    if valid_values.numel() > 0 and torch.any(valid_values <= 0):
        min_value = float(valid_values.min().detach())
        raise ValueError(
            f"{tensor_name} contains non-positive valid values ({min_value:.6g}) which cannot be used for log-depth regression"
        )
    return torch.log(values.clamp_min(eps))


def reg_loss(
    pts3d,
    gt_pts3d,
    valid_mask,
    gradient_loss=None,
    temporal_matching_loss=False,
    depth_reweight=False,
    regression_pts3d=None,
    regression_gt_pts3d=None,
):
    if regression_pts3d is None:
        regression_pts3d = pts3d
    if regression_gt_pts3d is None:
        regression_gt_pts3d = gt_pts3d

    first_frame_pts3d = pts3d[:, 0:1, ...]
    first_frame_gt_pts3d = gt_pts3d[:, 0:1, ...]
    first_frame_mask = valid_mask[:, 0:1, ...]
    first_frame_reg_pts3d = regression_pts3d[:, 0:1, ...]
    first_frame_reg_gt_pts3d = regression_gt_pts3d[:, 0:1, ...]

    other_frames_pts3d = pts3d[:, 1:, ...]
    other_frames_gt_pts3d = gt_pts3d[:, 1:, ...]
    other_frames_mask = valid_mask[:, 1:, ...]
    other_frames_reg_pts3d = regression_pts3d[:, 1:, ...]
    other_frames_reg_gt_pts3d = regression_gt_pts3d[:, 1:, ...]

    loss_reg_first_frame = torch.norm(
        first_frame_reg_gt_pts3d[first_frame_mask] - first_frame_reg_pts3d[first_frame_mask],
        dim=-1,
    )
    loss_reg_other_frames = torch.norm(
        other_frames_reg_gt_pts3d[other_frames_mask] - other_frames_reg_pts3d[other_frames_mask],
        dim=-1,
    )

    if depth_reweight:
        # Assuming z is the last channel. Use 1e-4 for numerical stability.
        z_first_frame = first_frame_gt_pts3d[..., -1][first_frame_mask].clamp(min=0.1)
        loss_reg_first_frame = loss_reg_first_frame / (z_first_frame + 0.3)

        z_other_frames = other_frames_gt_pts3d[..., -1][other_frames_mask].clamp(min=0.1)
        loss_reg_other_frames = loss_reg_other_frames / (z_other_frames + 0.3)

    if gradient_loss == "grad":
        bb, ss_f, hh, ww, nc = first_frame_pts3d.shape
        loss_grad_first_frame = gradient_loss_multi_scale(
            first_frame_pts3d.reshape(bb * ss_f, hh, ww, nc),
            first_frame_gt_pts3d.reshape(bb * ss_f, hh, ww, nc),
            first_frame_mask.reshape(bb * ss_f, hh, ww),
        )
        bb, ss_o, hh, ww, nc = other_frames_pts3d.shape
        loss_grad_other_frames = gradient_loss_multi_scale(
            other_frames_pts3d.reshape(bb * ss_o, hh, ww, nc),
            other_frames_gt_pts3d.reshape(bb * ss_o, hh, ww, nc),
            other_frames_mask.reshape(bb * ss_o, hh, ww),
        )

        # we all mean gradient loss
        loss_grad_other_frames *= ss_o // ss_f

    elif gradient_loss == "normal":
        bb, ss, hh, ww, nc = first_frame_pts3d.shape
        loss_grad_first_frame = gradient_loss_multi_scale(
            first_frame_pts3d.reshape(bb * ss, hh, ww, nc),
            first_frame_gt_pts3d.reshape(bb * ss, hh, ww, nc),
            first_frame_mask.reshape(bb * ss, hh, ww),
            gradient_loss_fn=normal_loss,
            scales=3,
        )
        bb, ss, hh, ww, nc = other_frames_pts3d.shape
        loss_grad_other_frames = gradient_loss_multi_scale(
            other_frames_pts3d.reshape(bb * ss, hh, ww, nc),
            other_frames_gt_pts3d.reshape(bb * ss, hh, ww, nc),
            other_frames_mask.reshape(bb * ss, hh, ww),
            gradient_loss_fn=normal_loss,
            scales=3,
        )
    else:
        loss_grad_first_frame = 0
        loss_grad_other_frames = 0

    loss_reg_first_frame = check_and_fix_inf_nan(loss_reg_first_frame, "loss_reg_first_frame")
    loss_reg_other_frames = check_and_fix_inf_nan(loss_reg_other_frames, "loss_reg_other_frames")

    if temporal_matching_loss:
        # B, S, H, W, 3
        pred_diff = pts3d[:, 1:] - pts3d[:, :-1]
        gt_diff = gt_pts3d[:, 1:] - gt_pts3d[:, :-1]
        valid_mask = valid_mask[:, 1:] & valid_mask[:, :-1]

        loss_temporal_matching = F.l1_loss(pred_diff[valid_mask], gt_diff[valid_mask], reduction="none")
        if depth_reweight:
            # Weight by the inverse depth of the current frame in the temporal pair
            z_gt_temporal = gt_pts3d[:, 1:, ..., -1][valid_mask]
            loss_temporal_matching = loss_temporal_matching / (z_gt_temporal.unsqueeze(-1) + 1e-4)

        loss_temporal_matching = check_and_fix_inf_nan(loss_temporal_matching, "loss_temporal_matching")
        valid_count = valid_mask.sum()
        loss_temporal_matching = (loss_temporal_matching.sum() / valid_count) if valid_count > 0 else 0
    else:
        loss_temporal_matching = 0

    return (
        loss_reg_first_frame,
        loss_reg_other_frames,
        loss_grad_first_frame,
        loss_grad_other_frames,
        loss_temporal_matching,
    )


def normal_loss(prediction, target, mask, cos_eps=1e-8, conf=None):
    """
    Computes the normal-based loss by comparing the angle between
    predicted normals and ground-truth normals.

    prediction: (B, H, W, 3) - Predicted 3D coordinates/points
    target:     (B, H, W, 3) - Ground-truth 3D coordinates/points
    mask:       (B, H, W)    - Valid pixel mask (1 = valid, 0 = invalid)

    Returns: scalar (averaged over valid regions)
    """
    pred_normals, pred_valids = point_map_to_normal(prediction, mask, eps=cos_eps)
    gt_normals, gt_valids = point_map_to_normal(target, mask, eps=cos_eps)

    all_valid = pred_valids & gt_valids  # shape: (4, B, H, W)

    # Early return if not enough valid points
    divisor = torch.sum(all_valid)
    if divisor < 10:
        return 0

    pred_normals = pred_normals[all_valid].clone()
    gt_normals = gt_normals[all_valid].clone()

    # Compute cosine similarity between corresponding normals
    # pred_normals and gt_normals are (4, B, H, W, 3)
    # We want to compare corresponding normals where all_valid is True
    dot = torch.sum(pred_normals * gt_normals, dim=-1)  # shape: (4, B, H, W)

    # Clamp dot product to [-1, 1] for numerical stability
    dot = torch.clamp(dot, -1 + cos_eps, 1 - cos_eps)

    # Compute loss as 1 - cos(theta), instead of arccos(dot) for numerical stability
    loss = 1 - dot  # shape: (4, B, H, W)

    # Return mean loss if we have enough valid points
    if loss.numel() < 10:
        return 0
    else:
        loss = check_and_fix_inf_nan(loss, "normal_loss")

        if conf is not None:
            conf = conf[None, ...].expand(4, -1, -1, -1)
            conf = conf[all_valid].clone()

            gamma = 1.0  # hard coded
            alpha = 0.2  # hard coded

            loss = gamma * loss * conf - alpha * torch.log(conf)
            return loss.mean()
        else:
            return loss.mean()


def point_map_to_normal(point_map, mask, eps=1e-6):
    """
    point_map: (B, H, W, 3)  - 3D points laid out in a 2D grid
    mask:      (B, H, W)     - valid pixels (bool)

    Returns:
      normals: (4, B, H, W, 3)  - normal vectors for each of the 4 cross-product directions
      valids:  (4, B, H, W)     - corresponding valid masks
    """

    with torch.cuda.amp.autocast(enabled=False):
        # Pad inputs to avoid boundary issues
        padded_mask = F.pad(mask, (1, 1, 1, 1), mode="constant", value=0)
        pts = F.pad(point_map.permute(0, 3, 1, 2), (1, 1, 1, 1), mode="constant", value=0).permute(0, 2, 3, 1)

        # Each pixel's neighbors
        center = pts[:, 1:-1, 1:-1, :]  # B,H,W,3
        up = pts[:, :-2, 1:-1, :]
        left = pts[:, 1:-1, :-2, :]
        down = pts[:, 2:, 1:-1, :]
        right = pts[:, 1:-1, 2:, :]

        # Direction vectors
        up_dir = up - center
        left_dir = left - center
        down_dir = down - center
        right_dir = right - center

        # Four cross products (shape: B,H,W,3 each)
        n1 = torch.cross(up_dir, left_dir, dim=-1)  # up x left
        n2 = torch.cross(left_dir, down_dir, dim=-1)  # left x down
        n3 = torch.cross(down_dir, right_dir, dim=-1)  # down x right
        n4 = torch.cross(right_dir, up_dir, dim=-1)  # right x up

        # Validity for each cross-product direction
        # We require that both directions' pixels are valid
        v1 = padded_mask[:, :-2, 1:-1] & padded_mask[:, 1:-1, 1:-1] & padded_mask[:, 1:-1, :-2]
        v2 = padded_mask[:, 1:-1, :-2] & padded_mask[:, 1:-1, 1:-1] & padded_mask[:, 2:, 1:-1]
        v3 = padded_mask[:, 2:, 1:-1] & padded_mask[:, 1:-1, 1:-1] & padded_mask[:, 1:-1, 2:]
        v4 = padded_mask[:, 1:-1, 2:] & padded_mask[:, 1:-1, 1:-1] & padded_mask[:, :-2, 1:-1]

        # Stack them to shape (4,B,H,W,3), (4,B,H,W)
        normals = torch.stack([n1, n2, n3, n4], dim=0)  # shape [4, B, H, W, 3]
        valids = torch.stack([v1, v2, v3, v4], dim=0)  # shape [4, B, H, W]

        # Normalize each direction's normal
        # shape is (4, B, H, W, 3), so dim=-1 is the vector dimension
        # clamp_min(eps) to avoid division by zero
        # lengths = torch.norm(normals, dim=-1, keepdim=True).clamp_min(eps)
        # normals = normals / lengths
        normals = F.normalize(normals, p=2, dim=-1, eps=eps)

        # Zero out invalid entries so they don't pollute subsequent computations
        # normals = normals * valids.unsqueeze(-1)

    return normals, valids


def gradient_loss(prediction, target, mask, conf=None, gamma=1.0, alpha=0.2):
    # prediction: B, H, W, C
    # target: B, H, W, C
    # mask: B, H, W

    mask = mask[..., None].expand(-1, -1, -1, prediction.shape[-1])
    M = torch.sum(mask, (1, 2, 3))

    diff = prediction - target
    diff = torch.mul(mask, diff)

    grad_x = torch.abs(diff[:, :, 1:] - diff[:, :, :-1])
    mask_x = torch.mul(mask[:, :, 1:], mask[:, :, :-1])
    grad_x = torch.mul(mask_x, grad_x)

    grad_y = torch.abs(diff[:, 1:, :] - diff[:, :-1, :])
    mask_y = torch.mul(mask[:, 1:, :], mask[:, :-1, :])
    grad_y = torch.mul(mask_y, grad_y)

    grad_x = grad_x.clamp(max=100)
    grad_y = grad_y.clamp(max=100)

    if conf is not None:
        conf = conf[..., None].expand(-1, -1, -1, prediction.shape[-1])
        conf_x = conf[:, :, 1:]
        conf_y = conf[:, 1:, :]
        gamma = 1.0
        alpha = 0.2

        grad_x = gamma * grad_x * conf_x - alpha * torch.log(conf_x)
        grad_y = gamma * grad_y * conf_y - alpha * torch.log(conf_y)

    image_loss = torch.sum(grad_x, (1, 2, 3)) + torch.sum(grad_y, (1, 2, 3))
    image_loss = check_and_fix_inf_nan(image_loss, "gradient_loss")

    divisor = torch.sum(M)

    if divisor == 0:
        return 0
    else:
        image_loss = torch.sum(image_loss) / divisor

    return image_loss


def gradient_loss_multi_scale(prediction, target, mask, scales=4, gradient_loss_fn=gradient_loss, conf=None):
    """
    Compute gradient loss across multiple scales
    """

    total = 0
    for scale in range(scales):
        step = pow(2, scale)

        total += gradient_loss_fn(
            prediction[:, ::step, ::step],
            target[:, ::step, ::step],
            mask[:, ::step, ::step],
            conf=conf[:, ::step, ::step] if conf is not None else None,
        )

    total = total / scales
    return total


def torch_quantile(
    input: torch.Tensor,
    q: float | torch.Tensor,
    dim: int | None = None,
    keepdim: bool = False,
    *,
    interpolation: str = "nearest",
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Better torch.quantile for one SCALAR quantile.

    Using torch.kthvalue. Better than torch.quantile because:
        - No 2**24 input size limit (pytorch/issues/67592),
        - Much faster, at least on big input sizes.

    Arguments:
        input (torch.Tensor): See torch.quantile.
        q (float): See torch.quantile. Supports only scalar input
            currently.
        dim (int | None): See torch.quantile.
        keepdim (bool): See torch.quantile. Supports only False
            currently.
        interpolation: {"nearest", "lower", "higher"}
            See torch.quantile.
        out (torch.Tensor | None): See torch.quantile. Supports only
            None currently.
    """
    # https://github.com/pytorch/pytorch/issues/64947
    # Sanitization: q
    try:
        q = float(q)
        assert 0 <= q <= 1
    except Exception:
        raise ValueError(f"Only scalar input 0<=q<=1 is currently supported (got {q})!")

    # Sanitization: dim
    # Because one cannot pass  `dim=None` to `squeeze()` or `kthvalue()`
    if dim_was_none := dim is None:
        dim = 0
        input = input.reshape((-1,) + (1,) * (input.ndim - 1))

    # Sanitization: inteporlation
    if interpolation == "nearest":
        inter = round
    elif interpolation == "lower":
        inter = floor
    elif interpolation == "higher":
        inter = ceil
    else:
        raise ValueError(
            f"Supported interpolations currently are {{'nearest', 'lower', 'higher'}} (got '{interpolation}')!"
        )

    # Sanitization: out
    if out is not None:
        raise ValueError(f"Only None value is currently supported for out (got {out})!")

    # Logic
    k = inter(q * (input.shape[dim] - 1)) + 1
    out = torch.kthvalue(input, k, dim, keepdim=True, out=out)[0]

    # Rectification: keepdim
    if keepdim:
        return out
    if dim_was_none:
        return out.squeeze()
    else:
        return out.squeeze(dim)
