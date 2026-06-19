# Training R3

Training code for R3 (relative-pose regression on a partially fine-tuned Depth
Anything 3 backbone). Built on PyTorch Lightning + Hydra.

> **Non-commercial research use only.** This code adapts components from
> DUSt3R / CroCo / CUT3R / VGGT. See [`NOTICE`](./NOTICE).

## Overview

R3 trains a lightweight pairwise pose decoder (`CameraDecRel`) and a per-edge
confidence head on top of DA3-large features, supervised by a relative-camera
loss (`CausalLoss`). Optional DA3 teacher distillation is available through the
`distillation=da3_teacher` config group. The default release config uses
`freeze: global, cam_dec`: local/frame-attention backbone blocks and the depth
head remain frozen, while global/cross-frame backbone blocks and the relative
camera decoder are trainable. Of the ~423M parameters, ~121M are trainable.

Two example configs are shipped:

| experiment   | views | notes                                          |
|--------------|-------|------------------------------------------------|
| `r3`         | 4-32  | base model (→ released `r3` checkpoint)        |
| `r3_long`    | 32-100 | single-stage 4-GPU long-context finetune, initialized from `r3` |

## Setup

```bash
# from the repo root, in the r3 environment
pip install -e .
```

The top-level `requirements.txt` includes the training entry-point dependencies
(PyTorch Lightning, Hydra, `rootutils`, `lightning-bolts`, `wandb`). If you
install only package metadata, use `pip install -e ".[training]"`.

## Environment variables

Paths are not hardcoded. Set these before launching:

| variable           | meaning                                                            |
|--------------------|--------------------------------------------------------------------|
| `R3_DATA_ROOT`     | root of the CUT3R-preprocessed datasets (required)                 |
| `R3_TEACHER_CKPT`  | DA3 teacher checkpoint — only needed with `distillation=da3_teacher`|
| `R3_DA3_BACKBONE`  | optional: DA3-large weights to warm-start the backbone             |
| `R3_INIT_CKPT`     | for `r3_long`: the trained `r3` checkpoint to initialize from      |

Download DA3 weights (backbone + teacher) from
<https://huggingface.co/depth-anything>.

## Teacher distillation (optional)

Teacher distillation is **off by default** — training uses the relative-camera
loss with depth supervision on all datasets, and no teacher checkpoint is
required. To enable DA3 teacher distillation, add `distillation=da3_teacher`
and set `R3_TEACHER_CKPT`. The teacher's depth-distillation term only applies
to real (non-synthetic) datasets.

## Data

No dataset data is distributed with this repo. Set `R3_DATA_ROOT` to the root
that contains the preprocessed dataset folders referenced by the Hydra config.

Most loaders in `R3/training/datasets/` expect the **CUT3R** preprocessing
layout. For CUT3R datasets, use the same preprocessing scripts and directory
conventions as [CUT3R](https://github.com/CUT3R/CUT3R), then point the config
entry at the resulting folder.

The repo also includes several R3-specific or locally adapted loaders:

| loader | expected root under `R3_DATA_ROOT` | notes |
|--------|------------------------------------|-------|
| `Aria_Seq` | `processed_ase_2k/`; `r3_long` uses `ase_processed/` | Custom Project Aria / ASE sequence loader. The loader is included; preprocessing should produce numeric scene folders with `color/`, `depth/`, `pose/`, and `intrinsic/`. |
| `OmniWorldGame_Multi` | `omniworld_game_processed/`; `r3_long` uses `OmniWorld_game/` | OmniWorld-Game loader. Download OmniWorld-Game from the official dataset source and unpack/extract it into scene folders containing `color/`, `depth/`, `camera/`, and `split_info.json`. |
| `TartanGround_Multi` | `tartanground/` in `r3_long` | Custom TartanGround loader. Prepare with `scripts/prepare_tartanground.py`; expected per-scene folders contain `rgb/`, `depth/`, and `cam/`. |
| `KITTI360_Multi` | `kitti-360/processed/` in `r3_long` | Custom KITTI-360 loader. Prepare with `scripts/prepare_kitti360.py`; expected per-sequence folders contain `rgb/`, `cam/`, and optional `depth/`. Optional fused point cloud depth maps can be rendered with `scripts/render_kitti360_fused_pc.py`. |

The custom loader code is included in this repository. The TartanGround and
KITTI-360 preprocessing scripts use release-friendly relative defaults; pass
explicit `--raw-root` and `--out-root` paths for your local data:

```bash
python scripts/prepare_tartanground.py \
  --raw-root /path/to/tartanground/_raw \
  --out-root /path/to/cut3r_data/tartanground \
  --trajectories House/Data_omni/P0000

python scripts/prepare_kitti360.py \
  --raw-root /path/to/KITTI-360 \
  --out-root /path/to/cut3r_data/kitti-360/processed \
  --sequences 2013_05_28_drive_0000_sync

python scripts/render_kitti360_fused_pc.py \
  --processed-root /path/to/cut3r_data/kitti-360/processed \
  --semantics-root /path/to/KITTI-360/data_3d_semantics \
  --perspective-txt /path/to/KITTI-360/calibration/perspective.txt \
  --sequences 2013_05_28_drive_0000_sync
```

OmniWorldGame is loaded from the
downloaded/extracted OmniWorld-Game structure.

## Launch

```bash
# base model (no teacher)
R3_DATA_ROOT=/path/to/cut3r \
  python R3/training/train.py experiment=r3 trainer=gpu

# base model with DA3 teacher distillation enabled
R3_DATA_ROOT=/path/to/cut3r R3_TEACHER_CKPT=/path/to/da3_teacher.safetensors \
  python R3/training/train.py experiment=r3 distillation=da3_teacher trainer=gpu

# long-context finetune from a trained r3 checkpoint
R3_DATA_ROOT=/path/to/cut3r R3_INIT_CKPT=/path/to/r3.safetensors \
  python R3/training/train.py experiment=r3_long trainer=ddp trainer.devices=4
```

### Smoke test

`experiment=smoke` runs two bounded train steps on a single dataset with
distillation disabled, to verify the data → model → loss → backward path:

```bash
R3_DATA_ROOT=/path/to/cut3r python R3/training/train.py experiment=smoke trainer=gpu
```

## Reproducibility note

The public configs are intended to reproduce the released training setup as
closely as possible with public assets and the documented processed datasets.
The released `r3` checkpoint was produced through an internal multi-stage
schedule, so runs started from public DA3 weights may have
differences. The released `r3_long` checkpoint follows the public
recipe more directly: a single-stage 32-100 view finetune from `r3` on 4 GPUs.
