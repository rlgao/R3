# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import re
import torch
import matplotlib.pyplot as plt
import wandb
import torch.nn.functional as F
from lightning import LightningModule
from lightning.pytorch.loggers.wandb import WandbLogger
from torchmetrics import MeanMetric
from torchmetrics.aggregation import BaseAggregator
from pl_bolts.optimizers.lr_scheduler import LinearWarmupCosineAnnealingLR

from R3.training.training_utils import pylogger
from R3.training.utils.geometry import inv
from R3.utils.pose_enc import pose_encoding_to_extri_intri

log = pylogger.RankedLogger(__name__, rank_zero_only=True)


class AccumulatedSum(BaseAggregator):
    def __init__(
        self,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            fn="sum",
            default_value=torch.tensor(0.0, dtype=torch.long),
            nan_strategy="warn",
            state_name="sum_value",
            sync_on_compute=False,
            **kwargs,
        )

    def update(self, value: int) -> None:
        self.sum_value += value

    def compute(self) -> torch.LongTensor:
        return self.sum_value


class MultiViewDUSt3RLitModule(LightningModule):
    def __init__(
        self,
        net: torch.nn.Module,
        train_criterion: torch.nn.Module,
        validation_criterion: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler,
        compile: bool,
        pretrained: Optional[str] = None,
        resume_from_checkpoint: Optional[str] = None,
        eval_use_pts3d_from_local_head: bool = True,
        enable_wandb_watch: bool = False,
        train_visualization_every_n_steps: int = 0,
    ) -> None:
        super().__init__()

        self.save_hyperparameters(logger=False, ignore=["net", "train_criterion", "validation_criterion"])

        self.net = net
        self.train_criterion = train_criterion
        self.validation_criterion = validation_criterion
        self.pretrained = pretrained
        self.resume_from_checkpoint = resume_from_checkpoint
        self.eval_use_pts3d_from_local_head = eval_use_pts3d_from_local_head

        # use register_buffer to save these with checkpoints
        # so that when we resume training, these bookkeeping variables are preserved
        self.register_buffer("epoch_fraction", torch.tensor(0.0, dtype=torch.float32, device=self.device))
        self.register_buffer("train_total_samples", torch.tensor(0, dtype=torch.long, device=self.device))
        self.register_buffer("train_total_images", torch.tensor(0, dtype=torch.long, device=self.device))

        self.train_total_samples_per_step = AccumulatedSum()  # these need to be reduced across GPUs, so use Metric
        self.train_total_images_per_step = AccumulatedSum()  # these need to be reduced across GPUs, so use Metric

        self.val_loss = MeanMetric()

    @classmethod
    def load_for_inference(cls, net: torch.nn.Module):
        lit_module = cls(
            net=net,
            train_criterion=None,
            validation_criterion=None,
            optimizer=None,
            scheduler=None,
            compile=False,
        )
        lit_module.eval()
        return lit_module

    def forward(self, views: List[Dict[str, torch.Tensor]]) -> Any:
        return self.net(views)

    def _prepare_checkpoint_state_dict(self, state_dict: Dict[str, Any] | None) -> None:
        if not isinstance(state_dict, dict):
            return

        da3 = getattr(self.net, "da3", None)
        aux_cam_decs = getattr(da3, "aux_cam_decs", None)
        if aux_cam_decs is not None and len(aux_cam_decs) == 0:
            aux_prefix = "net.da3.aux_cam_decs."
            dropped_aux_keys = [key for key in state_dict if key.startswith(aux_prefix)]
            for key in dropped_aux_keys:
                del state_dict[key]
            if dropped_aux_keys:
                log.info(f"Dropped {len(dropped_aux_keys)} unused aux-camera decoder keys from checkpoint.")

    def load_state_dict(self, state_dict: Dict[str, Any], strict: bool = True, assign: bool = False):
        state_dict = dict(state_dict)
        self._prepare_checkpoint_state_dict(state_dict)
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def on_load_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        # Legacy: if the checkpoint does not contain the epoch_fraction, train_total_samples, and train_total_images
        # we manually add them to the checkpoint
        # if self.trainer.strategy.strategy_name != "deepseed":
        #     if checkpoint["state_dict"].get("epoch_fraction") is None:
        #         checkpoint["state_dict"]["epoch_fraction"] = self.epoch_fraction
        #     if checkpoint["state_dict"].get("train_total_samples") is None:
        #         checkpoint["state_dict"]["train_total_samples"] = self.train_total_samples
        #     if checkpoint["state_dict"].get("train_total_images") is None:
        #         checkpoint["state_dict"]["train_total_images"] = self.train_total_images
        self._prepare_checkpoint_state_dict(checkpoint.get("state_dict"))

    def on_train_start(self) -> None:
        """Lightning hook that is called when training begins."""
        # by default lightning executes validation step sanity checks before training starts,
        # so it's worth to make sure validation metrics don't store results from these checks
        self.val_loss.reset()

        # the wandb logger lives in self.loggers
        # find the wandb logger and only enable watch hooks when explicitly requested
        self.wandb_logger = None
        for logger in self.loggers:
            if isinstance(logger, WandbLogger):
                self.wandb_logger = logger
                self._configure_wandb_media_metrics()
                if self.hparams.enable_wandb_watch:
                    self.wandb_logger.watch(self.net, log="all", log_freq=500, log_graph=False)
                else:
                    log.info("Skipping wandb.watch to avoid gradient hook memory growth during training.")
                break

    def _configure_wandb_media_metrics(self) -> None:
        """Bind visualization media to Lightning's global-step axis in W&B."""
        wandb_logger = getattr(self, "wandb_logger", None)
        if wandb_logger is None:
            return

        experiment = wandb_logger.experiment
        experiment.define_metric("trainer/global_step")
        for key in ("train/depth_visualization", "train/pose_visualization", "train/rel_conf_lowertri"):
            experiment.define_metric(key, step_metric="trainer/global_step")

    def _log_wandb_media_payload(self, media_payload: Dict[str, Any]) -> None:
        """Log W&B media without creating a separate history commit for the same training step."""
        wandb_logger = getattr(self, "wandb_logger", None)
        if wandb_logger is None or not media_payload:
            return

        payload = dict(media_payload)
        payload["trainer/global_step"] = self.global_step
        wandb_logger.experiment.log(payload, commit=False)

    def on_train_epoch_start(self) -> None:
        # save initial checkpoint to check pretrained model
        # if self.trainer.global_step == 0:
        #     checkpoint_path = os.path.join(self.trainer.checkpoint_callback.dirpath, "step_0.ckpt")
        #     self.trainer.save_checkpoint(checkpoint_path)

        # Set epoch on dataset and sampler so shuffling varies across epochs.
        # trainer.train_dataloader is a CombinedLoader in Lightning 2.x,
        # which lacks .dataset/.batch_sampler — unwrap to get the real DataLoaders.
        combined = self.trainer.train_dataloader
        dataloaders = combined.flattened if hasattr(combined, "flattened") else [combined]
        for dl in dataloaders:
            if hasattr(dl, "dataset") and hasattr(dl.dataset, "set_epoch"):
                dl.dataset.set_epoch(self.current_epoch)
            if hasattr(dl, "sampler") and hasattr(dl.sampler, "set_epoch"):
                dl.sampler.set_epoch(self.current_epoch)
            if hasattr(dl, "batch_sampler") and hasattr(dl.batch_sampler, "set_epoch"):
                dl.batch_sampler.set_epoch(self.current_epoch)

    def on_validation_epoch_start(self) -> None:
        # our custom dataset and sampler has to have epoch set by calling set_epoch
        for loader in self.trainer.val_dataloaders:
            if hasattr(loader, "dataset") and hasattr(loader.dataset, "set_epoch"):
                loader.dataset.set_epoch(0)
            if hasattr(loader, "sampler") and hasattr(loader.sampler, "set_epoch"):
                loader.sampler.set_epoch(0)

    def model_step(
        self,
        batch: List[Dict[str, torch.Tensor]],
        criterion: torch.nn.Module,
    ) -> Tuple[torch.Tensor, Dict]:
        device = self.device

        # Move data to device
        for view in batch:
            for name in "img pts3d valid_mask camera_pose camera_intrinsics F_matrix corres".split():
                if name in view:
                    view[name] = view[name].to(device, non_blocking=True)

        views = batch

        preds = self.forward(views)

        # Compute the loss in higher precision
        with torch.autocast(device_type=self.device.type, dtype=torch.float32):
            loss, loss_details = criterion(views, preds) if criterion is not None else None

        return views, preds, loss, loss_details

    def _log_depth_visualization(self, views, preds, step_freq=1000):
        if step_freq <= 0:
            return

        if self.global_step % step_freq != 0:
            return

        # Only log on rank 0
        if self.trainer.global_rank != 0:
            return

        # Avoid duplicate logging under gradient accumulation
        if getattr(self, "_last_depth_vis_step", -1) == self.global_step:
            return
        self._last_depth_vis_step = self.global_step

        wandb_logger = getattr(self, "wandb_logger", None)
        if wandb_logger is None:
            return

        # Check if we have depth in preds
        if "depth" not in preds:
            return

        # Use at most 4 samples in the batch so each panel shows multiple examples.
        num_log = min(4, views[0]["img"].shape[0])
        depth_figs = []

        for b_idx in range(num_log):
            # views is a list of dicts, each dict has "img" [B, 3, H, W]
            # preds["depth"] is [B, S, H, W, 1]

            S = len(views)

            # Create figure
            # Rows: Image, GT Depth, Student Depth
            fig, axes = plt.subplots(3, S, figsize=(4 * S, 9))
            if S == 1:
                axes = axes[:, None]

            for s in range(S):
                # 1. Image
                img_tensor = views[s]["img"][b_idx]  # [3, H, W]
                img_np = (img_tensor.permute(1, 2, 0).detach().cpu().float().numpy() + 1.0) / 2.0
                img_np = np.clip(img_np, 0, 1)

                ax = axes[0, s]
                ax.imshow(img_np)
                ax.set_title(f"View {s} Image")
                ax.axis("off")

                # 2. GT Depth
                if "depthmap" in views[s]:
                    gt_depth_tensor = views[s]["depthmap"][b_idx]  # [H, W]
                    gt_depth_np = gt_depth_tensor.detach().cpu().float().numpy()

                    ax = axes[1, s]
                    ax.imshow(gt_depth_np, cmap="inferno")
                    ax.set_title(f"View {s} GT Depth")
                    ax.axis("off")

                # 3. Student Depth
                if preds["depth"] is None:
                    continue

                student_depth_tensor = preds["depth"][b_idx, s, ..., 0]  # [H, W]
                student_depth_np = student_depth_tensor.detach().cpu().float().numpy()

                ax = axes[2, s]
                ax.imshow(student_depth_np, cmap="inferno")
                ax.set_title(f"View {s} Student Depth")
                ax.axis("off")

            plt.tight_layout()
            depth_figs.append(wandb.Image(fig))
            plt.close(fig)

        media_payload = {"train/depth_visualization": depth_figs}

        pose_figs = self._log_pose_visualization(views, preds)
        if pose_figs:
            media_payload["train/pose_visualization"] = pose_figs

        rel_conf_figs = self._log_rel_conf_visualization(preds)
        if rel_conf_figs:
            media_payload["train/rel_conf_lowertri"] = rel_conf_figs

        # Attach media to the current Lightning step instead of creating a separate W&B history commit.
        self._log_wandb_media_payload(media_payload)

    def _log_rel_conf_visualization(self, preds):
        if "rel_pose_conf_list" not in preds or preds["rel_pose_conf_list"] is None:
            return []

        rel_conf_list = preds["rel_pose_conf_list"]
        if len(rel_conf_list) == 0 or rel_conf_list[-1] is None:
            return []

        rel_conf_last = rel_conf_list[-1]
        if not isinstance(rel_conf_last, torch.Tensor):
            return []

        # Use at most 4 samples in the batch
        num_log = min(4, rel_conf_last.shape[0])
        rel_conf_figs = []

        for b_idx in range(num_log):
            if rel_conf_last.ndim == 3:
                conf_logits = rel_conf_last[b_idx].detach().float().cpu()  # [S, S]
            elif rel_conf_last.ndim == 2:
                conf_logits = rel_conf_last.detach().float().cpu()  # [S, S]
            else:
                return

            # UPDATED: Use softplus instead of sigmoid
            conf_val = F.softplus(conf_logits)

            rel_mask = None
            if "rel_pose_mask_list" in preds and preds["rel_pose_mask_list"] is not None:
                if (
                    len(preds["rel_pose_mask_list"]) > 0
                    and preds["rel_pose_mask_list"][-1] is not None
                    and isinstance(preds["rel_pose_mask_list"][-1], torch.Tensor)
                ):
                    rel_mask_last = preds["rel_pose_mask_list"][-1]
                    if rel_mask_last.ndim == 3:
                        rel_mask = rel_mask_last[b_idx].detach().bool().cpu()
                    elif rel_mask_last.ndim == 2:
                        rel_mask = rel_mask_last.detach().bool().cpu()

            if rel_mask is None:
                rel_mask = torch.ones_like(conf_val, dtype=torch.bool)

            if rel_mask.shape != conf_val.shape:
                return []

            # Logic to handle causal pair orientation
            upper_valid = torch.triu(rel_mask, diagonal=1).sum()
            lower_valid = torch.tril(rel_mask, diagonal=-1).sum()
            if upper_valid > lower_valid:
                conf_val = conf_val.transpose(0, 1)
                rel_mask = rel_mask.transpose(0, 1)

            lower_tri = torch.tril(torch.ones_like(rel_mask, dtype=torch.bool), diagonal=-1)
            valid_lower = lower_tri & rel_mask

            conf_np = conf_val.numpy()
            # norm to [0, 1] for better visualization, but keep the original values in the log for wandb histogram
            conf_np = (conf_np - conf_np.min()) / (conf_np.max() - conf_np.min() + 1e-8)
            conf_vis = np.full_like(conf_np, np.nan)
            conf_vis[valid_lower.numpy()] = conf_np[valid_lower.numpy()]

            fig, ax = plt.subplots(figsize=(6, 5))

            current_max = np.nanmax(conf_vis) if np.any(~np.isnan(conf_vis)) else 1.0
            im = ax.imshow(conf_vis, cmap="viridis", vmin=0.0, vmax=max(1.0, current_max))

            ax.set_title(f"Rel Confidence (Softplus) Lower-Tri (Step {self.global_step}, Batch {b_idx})")
            ax.set_xlabel("frame index")
            ax.set_ylabel("frame index")
            ax.set_xticks(np.arange(conf_vis.shape[1]))
            ax.set_yticks(np.arange(conf_vis.shape[0]))
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            plt.tight_layout()
            rel_conf_figs.append(wandb.Image(fig))
            plt.close(fig)

        return rel_conf_figs

    def _log_pose_visualization(self, views, preds):
        has_abs_pose_outputs = "pose_enc_list" in preds and preds["pose_enc_list"]
        has_rel_pose_vis = "rel_top3_pose_enc" in preds and preds["rel_top3_pose_enc"] is not None
        if not has_abs_pose_outputs and not has_rel_pose_vis:
            return []
        has_relcam_outputs = (
            "rel_pose_enc_list" in preds
            and "rel_pose_conf_list" in preds
            and "rel_pose_mask_list" in preds
            and preds["rel_pose_enc_list"] is not None
            and preds["rel_pose_conf_list"] is not None
            and preds["rel_pose_mask_list"] is not None
        )

        # Use at most 4 samples in the batch
        num_log = min(4, views[0]["img"].shape[0])
        pose_figs = []

        for b_idx in range(num_log):
            S = len(views)

            # Get GT poses
            gt_extrinsics = torch.stack([v["camera_pose"] for v in views], dim=1)  # B, S, 4, 4
            # Align GT poses to the first camera
            anchor_camera_inv = inv(gt_extrinsics[:, 0:1, :, :])
            gt_extrinsic_aligned = inv(anchor_camera_inv @ gt_extrinsics)  # B, S, 4, 4

            R_gt = gt_extrinsic_aligned[b_idx, :, :3, :3]  # S, 3, 3
            T_gt = gt_extrinsic_aligned[b_idx, :, :3, 3]  # S, 3
            # Camera centers in world coordinates (cam0)
            C_gt = -torch.bmm(R_gt.transpose(1, 2), T_gt.unsqueeze(-1)).squeeze(-1)  # S, 3

            image_size_hw = views[0]["img"].shape[-2:]
            C_pred = None
            if has_abs_pose_outputs and not has_relcam_outputs:
                # Get predicted poses (last one)
                pred_pose_enc = preds["pose_enc_list"][-1]  # B, S, 9

                # Decode predicted poses
                pred_extrinsics, _ = pose_encoding_to_extri_intri(
                    pred_pose_enc,
                    image_size_hw=image_size_hw,
                    pose_encoding_type="absT_quaR_FoV",
                    build_intrinsics=False,
                )  # B, S, 3, 4

                R_pred = pred_extrinsics[b_idx, :, :3, :3]  # S, 3, 3
                T_pred = pred_extrinsics[b_idx, :, :3, 3]  # S, 3
                C_pred = -torch.bmm(R_pred.transpose(1, 2), T_pred.unsqueeze(-1)).squeeze(-1)  # S, 3

            C_rel = None
            if "rel_top3_pose_enc" in preds and preds["rel_top3_pose_enc"] is not None:
                rel_pose_enc = preds["rel_top3_pose_enc"]
                rel_extrinsics, _ = pose_encoding_to_extri_intri(
                    rel_pose_enc,
                    image_size_hw=image_size_hw,
                    pose_encoding_type="absT_quaR_FoV",
                    build_intrinsics=False,
                )
                R_rel = rel_extrinsics[b_idx, :, :3, :3]
                T_rel = rel_extrinsics[b_idx, :, :3, 3]
                C_rel = -torch.bmm(R_rel.transpose(1, 2), T_rel.unsqueeze(-1)).squeeze(-1)

            # Normalize scales for visualization
            # We want to compare the shapes, so we scale C_gt to match C_pred's scale roughly
            scale_gt = C_gt.abs().mean() + 1e-6
            scale_pred = C_pred.abs().mean() + 1e-6 if C_pred is not None else None

            C_gt_norm = C_gt / scale_gt
            C_pred_norm = C_pred / scale_pred if C_pred is not None else None
            C_rel_norm = None
            if C_rel is not None:
                scale_rel = C_rel.abs().mean() + 1e-6
                C_rel_norm = C_rel / scale_rel

            fig = plt.figure(figsize=(8, 8))
            ax = fig.add_subplot(111, projection="3d")

            C_gt_np = C_gt_norm.detach().cpu().float().numpy()
            C_pred_np = None
            if C_pred_norm is not None:
                C_pred_np = C_pred_norm.detach().cpu().float().numpy()

            ax.plot(C_gt_np[:, 0], C_gt_np[:, 1], C_gt_np[:, 2], "g-o", label="GT (scaled)")
            if C_pred_np is not None:
                ax.plot(
                    C_pred_np[:, 0],
                    C_pred_np[:, 1],
                    C_pred_np[:, 2],
                    "r-o",
                    label="Pred (scaled)",
                )
            if C_rel_norm is not None:
                C_rel_np = C_rel_norm.detach().cpu().float().numpy()
                ax.plot(
                    C_rel_np[:, 0],
                    C_rel_np[:, 1],
                    C_rel_np[:, 2],
                    "b-o",
                    label="Rel Greedy (scaled)",
                )

            # Add camera indices
            for i in range(S):
                ax.text(C_gt_np[i, 0], C_gt_np[i, 1], C_gt_np[i, 2], str(i), color="green")
                if C_pred_np is not None:
                    ax.text(C_pred_np[i, 0], C_pred_np[i, 1], C_pred_np[i, 2], str(i), color="red")
                if C_rel_norm is not None:
                    ax.text(
                        C_rel_np[i, 0],
                        C_rel_np[i, 1],
                        C_rel_np[i, 2],
                        str(i),
                        color="blue",
                    )

            ax.set_xlabel("X")
            ax.set_ylabel("Y")
            ax.set_zlabel("Z")
            ax.legend()
            ax.set_title(f"Pose Visualization (Step {self.global_step}, Batch {b_idx})")
            pose_figs.append(wandb.Image(fig))
            plt.close(fig)

        # Log to wandb
        return pose_figs

    def training_step(self, batch: List[Dict[str, torch.Tensor]], batch_idx: int) -> torch.Tensor:
        views, preds, loss, loss_details = self.model_step(batch, self.train_criterion)

        if not isinstance(
            loss, (torch.Tensor, dict, type(None))
        ):  # this will cause a lightning.fabric.utilities.exceptions.MisconfigurationException
            # log loss and the batch information to help debugging
            # use print instead of log because the logger only logs on rank 0, but this could happen on any rank
            print(f"Loss is not a tensor or dict but {type(loss)}, value: {loss}")
            print(f"Loss details: {loss_details}")
            print(f"Batch: {batch}")
            print(f"Batch index: {batch_idx}")
            print(f"Views: {views}")
            print(f"Preds: {preds}")
            loss = None  # set loss to None will still break the training loop in DDP, this is intended - we should fix the data to avoid nan loss in the first place
            return loss

        self.epoch_fraction = torch.tensor(
            self.trainer.current_epoch + batch_idx / self.trainer.num_training_batches,
            device=self.device,
        )

        self.log(
            "trainer/epoch",
            self.epoch_fraction,
            on_step=True,
            on_epoch=False,
            prog_bar=True,
        )
        self.log(
            "trainer/lr",
            self.trainer.lr_scheduler_configs[0].scheduler.get_last_lr()[0],
            on_step=True,
            on_epoch=False,
            prog_bar=True,
        )
        self.log("train/loss", loss, on_step=True, on_epoch=False, prog_bar=True)

        # log the details of the loss
        if loss_details is not None:
            emitted_train_keys = set()
            for key, value in loss_details.items():
                match = re.search(r"/(\d{1,2})$", key)
                if match and match.group(1) == "00":
                    stripped_key = key[: match.start()]
                    train_key = f"train/{stripped_key}"
                    if train_key not in emitted_train_keys:
                        self.log(
                            train_key,
                            value,
                            on_step=True,
                            on_epoch=False,
                            prog_bar=False,
                        )
                        emitted_train_keys.add(train_key)
                else:
                    self.log(
                        f"train_detail_{key}",
                        value,
                        on_step=True,
                        on_epoch=False,
                        prog_bar=False,
                    )

        # Log the total number of samples seen so far
        batch_size = views[0]["img"].shape[0]
        self.train_total_samples_per_step(batch_size)  # aggregate across all GPUs
        self.train_total_samples += self.train_total_samples_per_step.compute()  # accumulate across all steps
        self.train_total_samples_per_step.reset()
        self.log(
            "trainer/total_samples",
            self.train_total_samples.float(),
            on_step=True,
            on_epoch=False,
            prog_bar=False,
        )

        # Log the total number of images seen so far
        num_views = len(views)
        n_image_cur_step = batch_size * num_views
        self.train_total_images_per_step(n_image_cur_step)  # aggregate across all GPUs
        self.train_total_images += self.train_total_images_per_step.compute()  # accumulate across all steps
        self.train_total_images_per_step.reset()
        self.log(
            "trainer/total_images",
            self.train_total_images.float(),
            on_step=True,
            on_epoch=False,
            prog_bar=False,
        )

        self._log_depth_visualization(views, preds, step_freq=self.hparams.train_visualization_every_n_steps)

        # Periodic GPU memory cleanup to reduce fragmentation
        if batch_idx % 100 == 0:
            torch.cuda.empty_cache()

        return loss

    def validation_step(
        self,
        batch: List[Dict[str, torch.Tensor]],
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> torch.Tensor:
        views, preds, loss, loss_details = self.model_step(batch, self.validation_criterion)

        # Extract the dataset name and batch size
        dataset_name = views[0]["dataset"][
            0
        ]  # all views should have the same dataset name because we use "sequential" mode of CombinedLoader
        batch_size = views[0]["img"].shape[0]

        self.val_loss(loss)

        for key, value in loss_details.items():
            self.log(
                f"val_detail_{dataset_name}_{key}",
                value,
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                reduce_fx="mean",
                sync_dist=True,
                add_dataloader_idx=False,
                batch_size=batch_size,
            )
            match = re.search(r"/(\d{1,2})$", key)
            if match:
                stripped_key = key[: match.start()]
                self.log(
                    f"val/{dataset_name}_{stripped_key}",
                    value,
                    on_step=False,
                    on_epoch=True,
                    prog_bar=False,
                    reduce_fx="mean",
                    sync_dist=True,
                    add_dataloader_idx=False,
                    batch_size=batch_size,
                )

        loss_value = loss.detach().cpu().item()
        del loss, loss_details
        torch.cuda.empty_cache()

        del views, preds
        torch.cuda.empty_cache()

        return loss_value

    def on_validation_epoch_end(self) -> None:
        self.log("val/loss", self.val_loss, prog_bar=True)

        # if we dont do these, wandb for some reason cannot display the validation loss with them as the x-axis
        self.log("trainer/epoch", self.epoch_fraction, sync_dist=True)
        self.log(
            "trainer/total_samples",
            float(self.train_total_samples.cpu().item()),
            sync_dist=True,
            reduce_fx="sum",
        )
        self.log(
            "trainer/total_images",
            float(self.train_total_images.cpu().item()),
            sync_dist=True,
            reduce_fx="sum",
        )

    # def test_step(
    #     self, batch: List[Dict[str, torch.Tensor]], batch_idx: int
    # ) -> None:
    #     pass

    def configure_optimizers(self) -> Dict[str, Any]:
        # Group params by LR: mem_tokens (base), fresh adaptive params at higher LR, everything else
        # at base. register_tokens / learnable_anchor / state_proj are newly initialized (trained from
        # scratch while the rest continues from a pretrained ckpt), so they get a higher LR to catch up.
        new_param_keys = ("register_tokens", "learnable_anchor", "state_proj")
        mem_tokens_params = []
        new_adaptive_params = []
        other_params = []

        # Iterate local module params directly (faster than traversing DDP-wrapped module)
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if "mem_tokens" in name:
                mem_tokens_params.append(param)
            elif any(k in name for k in new_param_keys):
                new_adaptive_params.append(param)
            else:
                other_params.append(param)

        # Get base learning rate from optimizer config
        base_lr = self.hparams.optimizer.keywords.get("lr", 1e-4)
        mem_lr_multiplier = 1.0  # Apply 10x higher learning rate for mem_tokens
        new_param_lr_multiplier = 10.0  # Fresh adaptive params (registers / anchor / state_proj)

        # Create parameter groups with different learning rates
        param_groups = [{"params": other_params, "lr": base_lr}]
        if new_adaptive_params:
            param_groups.append({"params": new_adaptive_params, "lr": base_lr * new_param_lr_multiplier})
        if mem_tokens_params:
            param_groups.append({"params": mem_tokens_params, "lr": base_lr * mem_lr_multiplier})

        # Get optimizer kwargs excluding 'lr' since we set it per group
        optimizer_kwargs = {k: v for k, v in self.hparams.optimizer.keywords.items() if k != "lr"}
        optimizer = self.hparams.optimizer.func(param_groups, **optimizer_kwargs)

        if self.hparams.scheduler is not None:
            scheduler_config = self.hparams.scheduler

            # HACK: if the class is pl_bolts.optimizers.lr_scheduler.LinearWarmupCosineAnnealingLR,
            # both warmup_epochs and max_epochs should be scaled.
            # more specifically, max_epochs should be scaled to total number of steps that we will have during training,
            # and warmup_epochs should be scaled up proportionally.
            if scheduler_config.func is LinearWarmupCosineAnnealingLR:
                # Extract the keyword arguments from the partial object
                scheduler_kwargs = {k: v for k, v in scheduler_config.keywords.items()}
                original_warmup_epochs = scheduler_kwargs["warmup_epochs"]
                original_max_epochs = scheduler_kwargs["max_epochs"]

                total_steps = (
                    self.trainer.estimated_stepping_batches
                )  # total number of total steps in all training epochs

                # Scale warmup_epochs and max_epochs
                scaled_warmup_epochs = int(original_warmup_epochs * total_steps / original_max_epochs)
                scaled_max_epochs = total_steps

                # Update the kwargs with scaled values
                scheduler_kwargs.update(
                    {
                        "warmup_epochs": scaled_warmup_epochs,
                        "max_epochs": scaled_max_epochs,
                    }
                )

                # Re-initialize the scheduler with updated parameters
                scheduler = LinearWarmupCosineAnnealingLR(optimizer=optimizer, **scheduler_kwargs)
            else:
                scheduler = scheduler_config(optimizer=optimizer)

            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "name": "train/lr",  # put lr inside train group in loggers
                    "scheduler": scheduler,
                    "interval": ("step" if scheduler_config.func is LinearWarmupCosineAnnealingLR else "epoch"),
                    "frequency": 1,
                },
            }

        return {"optimizer": optimizer}

    def setup(self, stage: str) -> None:
        if self.hparams.compile and stage == "fit":
            self.net = torch.compile(self.net)

        # Load pretrained weights if available and not resuming
        # note that if resume_from_checkpoint is set, the Trainer is responsible for actually loading the checkpoint
        # so we are only using resume_from_checkpoint as a check of whether we should load the pretrained weights
        if self.pretrained and not self.resume_from_checkpoint:
            self._load_pretrained_weights()

    def _load_pretrained_weights(self) -> None:
        log.info(f"Loading pretrained: {self.pretrained}")
        state_dict = self._load_plain_state_dict(self.pretrained)

        if hasattr(self.net, "da3") and any(key.startswith("backbone.") for key in state_dict):
            model_keys = list(self.net.state_dict().keys())
            if any(key.startswith("da3.backbone.") for key in model_keys):
                log.info("Prepending 'da3.' prefix to pretrained state dict keys")
                state_dict = {f"da3.{key}": value for key, value in state_dict.items()}

        self._prepare_checkpoint_state_dict(state_dict)
        missing_keys, unexpected_keys = self.net.load_state_dict(state_dict, strict=False)
        log.info(f"Missing keys: {missing_keys}")
        log.info(f"Unexpected keys: {unexpected_keys}")
        if missing_keys or unexpected_keys:
            log.warning(f"Found {len(missing_keys)} missing and {len(unexpected_keys)} unexpected keys")

    @staticmethod
    def _load_plain_state_dict(checkpoint_path: str) -> Dict[str, torch.Tensor]:
        """Load a plain model state dict from Lightning or safetensors checkpoints."""
        if checkpoint_path.endswith(".safetensors"):
            from safetensors.torch import load_file

            checkpoint = load_file(checkpoint_path)
        else:
            checkpoint = torch.load(checkpoint_path, weights_only=False, map_location="cpu")

        state_dict = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint
        if not isinstance(state_dict, dict):
            raise ValueError(f"Expected a state dict in checkpoint: {checkpoint_path}")

        for prefix in ("model.", "net.", "module."):
            if any(key.startswith(prefix) for key in state_dict):
                state_dict = {k[len(prefix) :] if k.startswith(prefix) else k: v for k, v in state_dict.items()}
                log.info(f"Removed '{prefix}' prefix from pretrained state dict")
                break

        return state_dict
