"""Render KITTI-360 accumulated fused point cloud into per-frame depth maps.

For each frame in a sequence's processed RGB+pose set, this script:
  1. Identifies the static (and optionally dynamic) chunk .ply files whose
     frame-id range overlaps the frame.
  2. Transforms the chunk's xyz points into the camera frame using the
     existing c2w pose from `cam/<basename>.npz`.
  3. Projects with `P_rect_00` from `calibration/perspective.txt` and z-buffers
     into a (H, W) float32 depth map.
  4. Saves the depth map as `processed/<sequence>/depth/<basename>.npy` (meters).

Chunk filename convention (KITTI-360): `<start_frame>_<end_frame>.ply`,
zero-padded 10-digit. We only project chunks whose [start, end] range plus a
small neighbor margin overlaps the current frame index.
"""

import argparse
import re
from pathlib import Path

import numpy as np

IMG_W = 1408
IMG_H = 376


def parse_p_rect_00(perspective_txt: Path) -> np.ndarray:
    """Read P_rect_00 (3x4) from KITTI-360 perspective.txt."""
    with perspective_txt.open() as f:
        for line in f:
            if line.startswith("P_rect_00:"):
                values = [float(v) for v in line.split(":", 1)[1].split()]
                return np.array(values, dtype=np.float64).reshape(3, 4)
    raise ValueError(f"P_rect_00 not found in {perspective_txt}")


def list_sequence_chunks(semantics_root: Path, sequence: str, *, include_dynamic: bool) -> list[Path]:
    """Return sorted .ply chunk paths for a sequence under data_3d_semantics/train."""
    seq_dir = semantics_root / "train" / sequence
    static_dir = seq_dir / "static"
    if not static_dir.is_dir():
        raise FileNotFoundError(f"Missing static dir: {static_dir}")
    chunks = sorted(static_dir.glob("*.ply"))
    if include_dynamic:
        dynamic_dir = seq_dir / "dynamic"
        if dynamic_dir.is_dir():
            chunks.extend(sorted(dynamic_dir.glob("*.ply")))
    return chunks


def load_chunk_xyz(ply_path: Path) -> np.ndarray:
    """Load just xyz from a KITTI-360 fused-PC ply chunk as float32 (N, 3)."""
    from plyfile import PlyData

    ply = PlyData.read(str(ply_path))
    el = ply["vertex"].data
    xyz = np.stack([el["x"], el["y"], el["z"]], axis=-1).astype(np.float32)
    return xyz


def render_depth(points_world: np.ndarray, c2w: np.ndarray, p_rect: np.ndarray) -> np.ndarray:
    """Project a world-frame point cloud into the rectified camera and return a z-buffered depth map."""
    w2c = np.linalg.inv(c2w.astype(np.float64))
    pts_h = np.concatenate([points_world.astype(np.float64), np.ones((points_world.shape[0], 1))], axis=1)
    pts_cam = (w2c @ pts_h.T).T[:, :3]
    z = pts_cam[:, 2]
    mask = z > 0.1
    if not mask.any():
        return np.zeros((IMG_H, IMG_W), dtype=np.float32)
    pts_cam = pts_cam[mask]
    z = z[mask]
    pts_cam_h = np.concatenate([pts_cam, np.ones((pts_cam.shape[0], 1))], axis=1)
    uvw = (p_rect @ pts_cam_h.T).T
    u = uvw[:, 0] / uvw[:, 2]
    v = uvw[:, 1] / uvw[:, 2]
    in_img = (u >= 0) & (u < IMG_W) & (v >= 0) & (v < IMG_H)
    u = u[in_img].astype(np.int32)
    v = v[in_img].astype(np.int32)
    z = z[in_img].astype(np.float32)
    depth = np.full((IMG_H, IMG_W), np.inf, dtype=np.float32)
    flat_idx = v * IMG_W + u
    order = np.argsort(-z)  # process far first so near overwrites
    flat_idx = flat_idx[order]
    z_sorted = z[order]
    depth.reshape(-1)[flat_idx] = z_sorted
    depth[~np.isfinite(depth)] = 0.0
    return depth


def assign_chunks_to_frames(chunks: list[Path], frame_ids: list[int], margin: int) -> dict[int, list[Path]]:
    """For each frame id, list chunk ply files whose [start-margin, end+margin] range covers that frame."""
    parsed = []
    for c in chunks:
        m = re.match(r"^(\d+)_(\d+)\.ply$", c.name)
        if m is None:
            continue
        parsed.append((int(m.group(1)), int(m.group(2)), c))
    parsed.sort()
    out: dict[int, list[Path]] = {fid: [] for fid in frame_ids}
    for start, end, path in parsed:
        for fid in frame_ids:
            if start - margin <= fid <= end + margin:
                out[fid].append(path)
    return out


def process_sequence(
    sequence: str,
    processed_root: Path,
    semantics_root: Path,
    perspective_txt: Path,
    *,
    include_dynamic: bool,
    chunk_margin: int,
) -> tuple[int, float]:
    """Render fused-PC depth for every frame in `processed/<sequence>/cam/` that lacks a depth file."""
    seq_dir = processed_root / sequence
    rgb_dir = seq_dir / "rgb"
    cam_dir = seq_dir / "cam"
    depth_dir = seq_dir / "depth"
    depth_dir.mkdir(parents=True, exist_ok=True)

    p_rect = parse_p_rect_00(perspective_txt)
    chunks = list_sequence_chunks(semantics_root, sequence, include_dynamic=include_dynamic)
    if not chunks:
        raise RuntimeError(f"No chunk .ply files for {sequence}")

    basenames = sorted(p.stem for p in cam_dir.glob("*.npz"))
    frame_ids = [int(b) for b in basenames]
    chunk_map = assign_chunks_to_frames(chunks, frame_ids, chunk_margin)

    # Cache loaded chunks lazily.
    chunk_cache: dict[Path, np.ndarray] = {}

    def get_xyz(p: Path) -> np.ndarray:
        if p not in chunk_cache:
            chunk_cache[p] = load_chunk_xyz(p)
        return chunk_cache[p]

    written = 0
    coverage_sum = 0.0
    for basename, fid in zip(basenames, frame_ids):
        out_path = depth_dir / f"{basename}.npy"
        if out_path.exists():
            continue
        relevant = chunk_map.get(fid, [])
        if not relevant:
            np.save(out_path, np.zeros((IMG_H, IMG_W), dtype=np.float32))
            written += 1
            continue
        xyz_parts = [get_xyz(p) for p in relevant]
        points_world = np.concatenate(xyz_parts, axis=0)

        cam_npz = np.load(cam_dir / f"{basename}.npz")
        c2w = cam_npz["pose"]
        depth = render_depth(points_world, c2w, p_rect)
        np.save(out_path, depth)
        written += 1
        coverage_sum += float((depth > 0).mean())
        # Free the cache periodically; chunks have ~5-20M points so memory grows fast.
        if len(chunk_cache) > 6:
            keep = set(relevant)
            for k in list(chunk_cache.keys()):
                if k not in keep:
                    del chunk_cache[k]

    coverage = coverage_sum / max(written, 1)
    return written, coverage


def parse_args() -> argparse.Namespace:
    """Build the CLI."""
    parser = argparse.ArgumentParser(description="Render KITTI-360 fused point cloud into per-frame depth.")
    parser.add_argument(
        "--processed-root",
        default="data/cut3r_data/kitti-360/processed",
        help="Path to the KITTI-360 cut3r-style processed sequences.",
    )
    parser.add_argument(
        "--semantics-root",
        default="data/cut3r_data/kitti-360/_raw/KITTI-360/data_3d_semantics",
        help="Path to KITTI-360 data_3d_semantics.",
    )
    parser.add_argument(
        "--perspective-txt",
        default="data/cut3r_data/kitti-360/_raw/KITTI-360/calibration/perspective.txt",
        help="Path to KITTI-360 calibration/perspective.txt.",
    )
    parser.add_argument("--sequences", nargs="+", required=True)
    parser.add_argument("--include-dynamic", action="store_true")
    parser.add_argument("--chunk-margin", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    """Entry point."""
    args = parse_args()
    processed_root = Path(args.processed_root)
    semantics_root = Path(args.semantics_root)
    perspective_txt = Path(args.perspective_txt)

    for sequence in args.sequences:
        n, coverage = process_sequence(
            sequence,
            processed_root,
            semantics_root,
            perspective_txt,
            include_dynamic=args.include_dynamic,
            chunk_margin=args.chunk_margin,
        )
        print(f"[{sequence}] wrote {n} depth maps; mean coverage {coverage:.3f}")


if __name__ == "__main__":
    main()
