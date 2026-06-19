import torch
import torch.nn as nn
import numpy as np
import types
import os
from depth_anything_3.api import DepthAnything3
from depth_anything_3.model.utils.transform import (
    extri_intri_to_pose_encoding,
)
from depth_anything_3.utils.geometry import affine_inverse
from addict import Dict


class DA3Teacher(nn.Module):
    def __init__(
        self,
        checkpoint_path,
        device,
        export_feat_layers=None,
        disable_depth_head: bool = False,
        offload_to_cpu: bool = False,
    ):
        super().__init__()
        self.checkpoint_path = checkpoint_path
        self.device = device
        self.model_device = torch.device("cpu") if offload_to_cpu else device
        self.export_feat_layers = export_feat_layers
        self.disable_depth_head = disable_depth_head
        self.model = self._load_model()

    def _load_model(self):
        print(f"Loading DA3 teacher from {self.checkpoint_path}...")

        load_path = self.checkpoint_path
        if os.path.isfile(load_path):
            load_path = os.path.dirname(load_path)

        # Use from_pretrained to load from local checkpoint directory
        if self.checkpoint_path.endswith(".safetensors") or os.path.exists(
            os.path.join(load_path, "model.safetensors")
        ):
            model = DepthAnything3.from_pretrained(load_path)
        else:  # Causal teacher or checkpoint loading
            print("Loading causal teacher from checkpoint")
            model = DepthAnything3(model_name="da3-large-causal")
            if os.path.exists(self.checkpoint_path) and self.checkpoint_path.endswith(".ckpt"):
                ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
                state_dict = ckpt.get("state_dict", ckpt)

                # Rename keys: net.da3. -> model.
                new_state_dict = {}
                for k, v in state_dict.items():
                    if k.startswith("net.da3."):
                        new_key = k.replace("net.da3.", "model.")
                        new_state_dict[new_key] = v
                    elif k.startswith("model."):
                        new_state_dict[k] = v

                msg = model.load_state_dict(new_state_dict, strict=False)
                print(f"Loaded checkpoint with message: {msg}")
            else:
                print(
                    f"Warning: {self.checkpoint_path} is not a .ckpt file or doesn't exist. "
                    "Returning uninitialized model."
                )

        model.to(self.model_device)
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        if self.disable_depth_head:
            self._disable_model_depth_head(model)
        return model

    def _disable_model_depth_head(self, model):
        """Remove depth heads and short-circuit depth forwarding to save memory/compute."""
        try:
            from depth_anything_3.model.da3 import (
                DepthAnything3Net,
                NestedDepthAnything3Net,
            )
        except Exception:
            return

        def _bind_no_depth(module):
            # Delete heavy head parameters and override depth branch
            if hasattr(module, "head"):
                module.head = None
            module.cam_dec, module.cam_enc = None, None

            def _no_depth(_self, feats, H, W):
                return Dict()

            module._process_depth_head = types.MethodType(_no_depth, module)

        net = getattr(model, "model", None)
        if net is None:
            return

        if isinstance(net, DepthAnything3Net):
            _bind_no_depth(net)
        elif isinstance(net, NestedDepthAnything3Net):
            _bind_no_depth(net.da3)
            _bind_no_depth(net.da3_metric)

    @staticmethod
    def normalize_images(imgs):
        # Normalize: [-1, 1] -> [0, 1] -> ImageNet
        imgs = (imgs + 1.0) * 0.5
        mean = torch.tensor([0.485, 0.456, 0.406], device=imgs.device).view(1, 1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=imgs.device).view(1, 1, 3, 1, 1)
        imgs = (imgs - mean) / std
        return imgs

    @staticmethod
    def _batch_scale_from_values(values, mask, mode="median", eps=1e-6):
        scales = []
        for b_idx in range(values.shape[0]):
            curr_vals = values[b_idx][mask[b_idx]]
            if curr_vals.numel() == 0:
                curr_scale = values.new_tensor(1.0)
            elif mode == "median":
                curr_scale = curr_vals.median()
            elif mode == "mean":
                curr_scale = curr_vals.mean()
            else:
                raise ValueError(f"Unsupported {mode=}, expected 'median' or 'mean'")
            scales.append(curr_scale)
        return torch.stack(scales, dim=0).clamp(min=eps, max=1e3)

    def _prepare_teacher_camera_inputs(self, views, batch_size):
        """Build extrinsics/intrinsics tensors for the Teacher's cam_enc.

        Camera translations are normalised by scene_scale (stored by the
        DataLoader) so that the Teacher's cam_enc receives inputs in the same
        scale range it was trained with.
        """
        gt_extrinsic_list = []
        gt_intrinsic_list = []

        for gt_view in views:
            c2w = gt_view["camera_pose"]
            if not torch.is_tensor(c2w):
                c2w = torch.as_tensor(c2w)
            c2w = c2w.to(self.model_device)
            if c2w.ndim == 2:
                c2w = c2w.unsqueeze(0).expand(batch_size, -1, -1)
            w2c = affine_inverse(c2w)
            gt_extrinsic_list.append(w2c)

            ixt = gt_view["camera_intrinsics"]
            if not torch.is_tensor(ixt):
                ixt = torch.as_tensor(ixt)
            ixt = ixt.to(self.model_device)
            if ixt.ndim == 2:
                ixt = ixt.unsqueeze(0).expand(batch_size, -1, -1)
            gt_intrinsic_list.append(ixt)

        gt_extrinsics = torch.stack(gt_extrinsic_list, dim=1)
        gt_intrinsics = torch.stack(gt_intrinsic_list, dim=1)

        # Normalise translations by scene_scale so the Teacher's cam_enc sees
        # the same scale distribution it was trained with.
        scene_scale = views[0].get("scene_scale", None)
        if scene_scale is not None:
            if not torch.is_tensor(scene_scale):
                scene_scale = torch.as_tensor(scene_scale)
            scene_scale = scene_scale.to(gt_extrinsics.device, dtype=gt_extrinsics.dtype).view(-1, 1, 1)
            gt_extrinsics = gt_extrinsics.clone()
            gt_extrinsics[:, :, :3, 3] = gt_extrinsics[:, :, :3, 3] / scene_scale.clamp(min=1e-6)

        return gt_extrinsics, gt_intrinsics

    @torch.no_grad()
    def forward(self, views):
        """
        Args:
            views: List of dicts, each containing "img" [B, 3, H, W] tensor.
                   Images are expected to be in [-1, 1] range.
        Returns:
            dict containing:
                - depth: [B, S, H, W] (absent if depth head disabled)
                - depth_conf: [B, S, H, W] (optional, absent if depth head disabled)
                - pose_enc_list: list of [B, S, 9] (optional)
                - aux: dict of auxiliary features
        """
        B = views[0]["img"].shape[0]
        S = len(views)
        H, W = views[0]["img"].shape[-2:]

        gt_extrinsics, gt_intrinsics = self._prepare_teacher_camera_inputs(views, B)

        # Stack images: [B, S, 3, H, W]
        imgs = torch.stack([v["img"] for v in views], dim=1)
        imgs = imgs.to(self.model_device)

        # Normalize: [-1, 1] -> [0, 1] -> ImageNet
        imgs = self.normalize_images(imgs)

        # Run inference
        prediction = self.model(
            imgs,
            export_feat_layers=self.export_feat_layers,
            ref_view_strategy="first",
            extrinsics=gt_extrinsics,
            intrinsics=gt_intrinsics,
        )

        depth = None
        depth_conf = None

        pose_enc_list = []

        aux = prediction.get("aux", {})
        for k, v in aux.items():
            if isinstance(v, torch.Tensor) and v.ndim == 4:
                # (B*S, C, Hf, Wf) -> (B, S, C, Hf, Wf)
                Hf, Wf = v.shape[-2:]
                C = v.shape[1]
                aux[k] = v.view(B, S, C, Hf, Wf)

        # If pose_enc_list is empty but we have extrinsics/intrinsics, compute it
        if "extrinsics" in prediction and "intrinsics" in prediction:
            # IMPORTANT: extrinsics from DA3 is world2cam
            extrinsics = prediction["extrinsics"]  # [B, S, 3, 4] #w2c
            intrinsics = prediction["intrinsics"]  # [B, S, 3, 3]
            # Ensure extrinsics is 3x4
            if extrinsics.shape[-2:] == (4, 4):
                extrinsics = extrinsics[..., :3, :]

            gt_t_norm = gt_extrinsics[:, :, :3, 3].norm(dim=-1)
            pred_t_norm = extrinsics[:, :, :3, 3].norm(dim=-1)
            gt_t_scale = self._batch_scale_from_values(
                gt_t_norm, torch.ones_like(gt_t_norm, dtype=torch.bool), mode="median"
            )
            pred_t_scale = self._batch_scale_from_values(
                pred_t_norm,
                torch.ones_like(pred_t_norm, dtype=torch.bool),
                mode="median",
            )
            extr_scale_factor = (gt_t_scale / pred_t_scale.clamp_min(1e-6)).view(B, 1, 1)
            extrinsics = extrinsics.clone()
            extrinsics[:, :, :3, 3] = extrinsics[:, :, :3, 3] * extr_scale_factor
            # print(
            #     "[DEBUG][DA3Teacher] extrinsics scale align "
            #     f"gt={float(gt_t_scale.mean()):.6f} pred={float(pred_t_scale.mean()):.6f} factor={float(extr_scale_factor.mean()):.6f}"
            # )

            pose_enc = extri_intri_to_pose_encoding(extrinsics, intrinsics, (H, W))
            pose_enc_list = [pose_enc]

        if not self.disable_depth_head and "depth" in prediction:
            depth = prediction["depth"].view(B, S, H, W)
            depth_conf = prediction.get("depth_conf", None)
            if depth_conf is not None:
                depth_conf = depth_conf.view(B, S, H, W)

            # gt_depth = torch.stack([v["depthmap"] for v in views], dim=1).to(
            #     self.model_device, dtype=depth.dtype
            # )
            # gt_valid = torch.stack([v["valid_mask"] for v in views], dim=1).to(
            #     self.model_device, dtype=torch.bool
            # )
            # if "sky_mask" in views[0]:
            #     sky_mask = torch.stack([v["sky_mask"] for v in views], dim=1).to(
            #         self.model_device, dtype=torch.bool
            #     )
            #     gt_valid = gt_valid & (~sky_mask)

            # gt_scale = self._batch_scale_from_values(
            #     gt_depth.abs(), gt_valid, mode="median"
            # )
            # pred_scale = self._batch_scale_from_values(
            #     depth.abs(), gt_valid, mode="median"
            # )
            # depth_scale_factor = (gt_scale / pred_scale.clamp_min(1e-6)).view(
            #     B, 1, 1, 1
            # )
            assert extr_scale_factor is not None, "Expected extrinsics to be present for depth scale alignment"
            depth = depth * extr_scale_factor.view(B, 1, 1, 1)
            # print(
            #     "[DEBUG][DA3Teacher] depth scale align "
            #     f"gt={float(gt_scale.mean()):.6f} pred={float(pred_scale.mean()):.6f} factor={float(depth_scale_factor.mean()):.6f}"
            # )

        outputs = {"pose_enc_list": pose_enc_list, "aux": aux}
        if depth is not None:
            outputs["depth"] = depth
            outputs["depth_conf"] = depth_conf
        return outputs
