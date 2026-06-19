"""Convert raw KITTI-360 perspective data into the cut3r-style RGB+pose layout.

Output layout (per sequence):
    processed/<sequence>/rgb/<basename>.jpg
    processed/<sequence>/cam/<basename>.npz   keys: pose (4x4 c2w), intrinsics (3x3)

Depth is intentionally skipped: KITTI-360 has no dense GT depth.
The KITTI360_Multi loader sets camera_only=True and replaces the missing depth
with a unit placeholder at runtime, so no `.npy` files are written here.
"""

import argparse
import re
import shutil
from pathlib import Path

import numpy as np


def parse_intrinsics(perspective_txt: Path) -> np.ndarray:
    """Read P_rect_00 from the KITTI-360 perspective.txt and return a 3x3 intrinsics matrix."""
    with perspective_txt.open() as f:
        for line in f:
            if line.startswith("P_rect_00:"):
                values = [float(v) for v in line.split(":", 1)[1].split()]
                p_rect = np.array(values, dtype=np.float64).reshape(3, 4)
                return p_rect[:3, :3].copy()
    raise ValueError(f"P_rect_00 not found in {perspective_txt}")


def parse_cam0_to_world(pose_txt: Path) -> dict[int, np.ndarray]:
    """Parse cam0_to_world.txt into a {frame_id: 4x4 c2w matrix} dict."""
    poses: dict[int, np.ndarray] = {}
    with pose_txt.open() as f:
        for line in f:
            tokens = line.split()
            if len(tokens) != 17:
                continue
            frame_id = int(tokens[0])
            mat = np.array([float(v) for v in tokens[1:]], dtype=np.float64).reshape(4, 4)
            poses[frame_id] = mat
    return poses


def kitti360_to_opencv_pose(pose: np.ndarray) -> np.ndarray:
    """Convert a KITTI-360 cam0->world pose into the OpenCV cam->world convention.

    KITTI-360 cam0 axes: x=right, y=down, z=forward (already OpenCV-compatible per the
    official rectified perspective calibration). The matrix in cam0_to_world.txt is
    therefore returned unchanged; this thin wrapper documents that decision.
    """
    return pose.astype(np.float64)


def basename_from_image(path: Path) -> str:
    """Return the zero-padded 10-digit frame id implied by a KITTI-360 png filename."""
    match = re.match(r"^(\d+)\.png$", path.name)
    if match is None:
        raise ValueError(f"Unexpected KITTI-360 image filename: {path}")
    return f"{int(match.group(1)):010d}"


def reencode_jpeg(src_png: Path, dst_jpg: Path, quality: int) -> None:
    """Re-encode a PNG to JPEG at the requested quality level."""
    import cv2

    image = cv2.imread(str(src_png), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Failed to read {src_png}")
    dst_jpg.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(dst_jpg), image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError(f"Failed to write {dst_jpg}")


def write_cam_npz(dst_npz: Path, pose: np.ndarray, intrinsics: np.ndarray) -> None:
    """Save a per-frame npz file matching the cut3r convention."""
    dst_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        dst_npz,
        pose=pose.astype(np.float32),
        intrinsics=intrinsics.astype(np.float32),
    )


def process_sequence(
    raw_root: Path,
    sequence: str,
    out_root: Path,
    jpeg_quality: int,
) -> tuple[int, np.ndarray]:
    """Process one KITTI-360 sequence into the cut3r-style layout. Returns (frame_count, intrinsics)."""
    # The image and poses zips both extract under <raw_root>/<sequence>/...; check both possible layouts.
    if (raw_root / "data_2d_raw" / sequence / "image_00" / "data_rect").is_dir():
        image_dir = raw_root / "data_2d_raw" / sequence / "image_00" / "data_rect"
    else:
        image_dir = raw_root / sequence / "image_00" / "data_rect"
    if (raw_root / "data_poses" / sequence / "cam0_to_world.txt").is_file():
        pose_file = raw_root / "data_poses" / sequence / "cam0_to_world.txt"
    else:
        pose_file = raw_root / sequence / "cam0_to_world.txt"
    perspective_file = raw_root / "calibration" / "perspective.txt"

    if not image_dir.is_dir():
        raise FileNotFoundError(f"Missing image directory: {image_dir}")
    if not pose_file.is_file():
        raise FileNotFoundError(f"Missing pose file: {pose_file}")
    if not perspective_file.is_file():
        raise FileNotFoundError(f"Missing calibration file: {perspective_file}")

    intrinsics = parse_intrinsics(perspective_file)
    poses = parse_cam0_to_world(pose_file)
    print(f"[{sequence}] loaded intrinsics:\n{intrinsics}")
    print(f"[{sequence}] loaded {len(poses)} poses from {pose_file.name}")

    out_seq = out_root / sequence
    rgb_out = out_seq / "rgb"
    cam_out = out_seq / "cam"
    rgb_out.mkdir(parents=True, exist_ok=True)
    cam_out.mkdir(parents=True, exist_ok=True)

    pngs = sorted(image_dir.glob("*.png"))
    written = 0
    skipped_no_pose = 0
    for png in pngs:
        basename = basename_from_image(png)
        frame_id = int(basename)
        if frame_id not in poses:
            skipped_no_pose += 1
            continue
        pose_opencv = kitti360_to_opencv_pose(poses[frame_id])
        reencode_jpeg(png, rgb_out / f"{basename}.jpg", jpeg_quality)
        write_cam_npz(cam_out / f"{basename}.npz", pose_opencv, intrinsics)
        written += 1

    print(f"[{sequence}] wrote {written} frames (skipped {skipped_no_pose} unposed, {len(pngs)} raw pngs)")
    return written, intrinsics


def parse_args() -> argparse.Namespace:
    """Build the CLI for the KITTI-360 preparation script."""
    parser = argparse.ArgumentParser(description="Prepare KITTI-360 perspective data for cut3r-style training.")
    parser.add_argument(
        "--raw-root",
        default="data/cut3r_data/kitti-360/_raw/KITTI-360",
        help="Path to the unzipped KITTI-360 directory (must contain data_2d_raw, data_poses, calibration).",
    )
    parser.add_argument(
        "--out-root",
        default="data/cut3r_data/kitti-360/processed",
        help="Output directory for the cut3r-style processed sequences.",
    )
    parser.add_argument(
        "--sequences",
        nargs="+",
        default=["2013_05_28_drive_0000_sync"],
        help="Sequence names to process (folder names under data_2d_raw).",
    )
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument(
        "--cleanup-raw",
        action="store_true",
        help="Delete the raw KITTI-360 directory after successful processing.",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for processing one or more KITTI-360 sequences."""
    args = parse_args()
    raw_root = Path(args.raw_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    total_frames = 0
    for sequence in args.sequences:
        frames, _ = process_sequence(raw_root, sequence, out_root, args.jpeg_quality)
        total_frames += frames

    print(f"Total frames written: {total_frames}")

    if args.cleanup_raw:
        if raw_root.exists():
            print(f"Removing raw KITTI-360 directory: {raw_root}")
            shutil.rmtree(raw_root)


if __name__ == "__main__":
    main()
