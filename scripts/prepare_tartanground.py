"""Convert raw TartanGround data into the cut3r-style RGB+depth+pose layout.

Output layout (per scene = env_traj_camera, e.g. House_P0000_lcam_front):
    processed/<scene>/rgb/<basename>.jpg    zero-padded 6-digit
    processed/<scene>/depth/<basename>.npy  float32 meters (invalid=0)
    processed/<scene>/cam/<basename>.npz    keys: pose (4x4 c2w OpenCV), intrinsics (3x3)

Pose conversion: TartanAir/TartanGround pose files store world-to-camera-NED-aligned
poses (tx ty tz qx qy qz qw) in NED frame. We rotate the camera-axis convention to
OpenCV (x=right, y=down, z=forward) by right-multiplying with R_camNED_to_camCV.
"""

import argparse
import re
import shutil
from pathlib import Path

import numpy as np


# NED camera axes (x=forward, y=right, z=down) -> OpenCV camera axes (x=right, y=down, z=forward).
# p_camNED = R_NED_CV @ p_camCV
R_NED_CV = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=np.float64)


# Pinhole intrinsics for all TartanGround pinhole cameras (640x640, fov=90deg).
INTRINSICS = np.array([[320.0, 0.0, 320.0], [0.0, 320.0, 320.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def quat_to_rot(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """Convert a (x, y, z, w) unit quaternion to a 3x3 rotation matrix."""
    n = qx * qx + qy * qy + qz * qz + qw * qw
    if n == 0.0:
        return np.eye(3, dtype=np.float64)
    s = 2.0 / n
    xx, yy, zz = qx * qx * s, qy * qy * s, qz * qz * s
    xy, xz, yz = qx * qy * s, qx * qz * s, qy * qz * s
    wx, wy, wz = qw * qx * s, qw * qy * s, qw * qz * s
    return np.array(
        [
            [1.0 - (yy + zz), xy - wz, xz + wy],
            [xy + wz, 1.0 - (xx + zz), yz - wx],
            [xz - wy, yz + wx, 1.0 - (xx + yy)],
        ],
        dtype=np.float64,
    )


def parse_pose_txt(pose_txt: Path) -> list[np.ndarray]:
    """Read a TartanAir/TartanGround pose_<cam>.txt and return per-frame 4x4 c2w matrices in OpenCV."""
    poses = []
    raw = np.loadtxt(pose_txt)
    if raw.ndim == 1:
        raw = raw[None, :]
    if raw.shape[1] != 7:
        raise ValueError(f"Unexpected pose column count {raw.shape[1]} in {pose_txt}")
    for row in raw:
        tx, ty, tz, qx, qy, qz, qw = row.tolist()
        R_world_camNED = quat_to_rot(qx, qy, qz, qw)
        t = np.array([tx, ty, tz], dtype=np.float64)
        T_world_camNED = np.eye(4, dtype=np.float64)
        T_world_camNED[:3, :3] = R_world_camNED
        T_world_camNED[:3, 3] = t
        # Right-multiply to rebase camera axes from NED to OpenCV.
        T_world_camCV = T_world_camNED.copy()
        T_world_camCV[:3, :3] = R_world_camNED @ R_NED_CV
        poses.append(T_world_camCV)
    return poses


def decode_depth_png(depth_png: Path) -> np.ndarray:
    """Decode a TartanGround 4-channel 8-bit PNG depth file into a float32 meters array."""
    import cv2

    depth_rgba = cv2.imread(str(depth_png), cv2.IMREAD_UNCHANGED)
    if depth_rgba is None:
        raise RuntimeError(f"Failed to read depth {depth_png}")
    if depth_rgba.ndim != 3 or depth_rgba.shape[2] != 4:
        raise ValueError(f"Unexpected depth shape {depth_rgba.shape} in {depth_png}")
    depth = depth_rgba.view("<f4")
    depth = np.squeeze(depth, axis=-1).astype(np.float32)
    return depth


def basename_from_image(path: Path) -> str:
    """Return the zero-padded 6-digit frame id implied by a TartanGround image filename."""
    match = re.match(r"^(\d+)_lcam_front\.png$", path.name)
    if match is None:
        raise ValueError(f"Unexpected TartanGround image filename: {path}")
    return f"{int(match.group(1)):06d}"


def basename_from_depth(path: Path) -> str:
    """Return the zero-padded 6-digit frame id implied by a TartanGround depth filename."""
    match = re.match(r"^(\d+)_lcam_front_depth\.png$", path.name)
    if match is None:
        raise ValueError(f"Unexpected TartanGround depth filename: {path}")
    return f"{int(match.group(1)):06d}"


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


def process_trajectory(
    raw_root: Path,
    env: str,
    data_type: str,
    traj_id: str,
    cam_name: str,
    out_root: Path,
    jpeg_quality: int,
) -> int:
    """Process one TartanGround trajectory (single camera) into cut3r-style layout. Returns frame count."""
    traj_dir = raw_root / env / data_type / traj_id
    image_dir = traj_dir / f"image_{cam_name}"
    depth_dir = traj_dir / f"depth_{cam_name}"
    pose_file = traj_dir / f"pose_{cam_name}.txt"

    if not image_dir.is_dir():
        raise FileNotFoundError(f"Missing image directory: {image_dir}")
    if not depth_dir.is_dir():
        raise FileNotFoundError(f"Missing depth directory: {depth_dir}")
    if not pose_file.is_file():
        raise FileNotFoundError(f"Missing pose file: {pose_file}")

    poses = parse_pose_txt(pose_file)
    image_pngs = sorted(image_dir.glob("*.png"))
    depth_pngs = sorted(depth_dir.glob("*.png"))
    if len(image_pngs) == 0:
        raise RuntimeError(f"No images in {image_dir}")
    if len(image_pngs) != len(depth_pngs):
        raise RuntimeError(f"Image count {len(image_pngs)} != depth count {len(depth_pngs)} in {traj_dir}")
    if len(image_pngs) != len(poses):
        # TartanAir convention: pose row i corresponds to frame i (0-indexed).
        raise RuntimeError(f"Image count {len(image_pngs)} != pose count {len(poses)} in {traj_dir}")

    scene_name = f"{env}_{traj_id}_{cam_name}"
    out_scene = out_root / scene_name
    rgb_out = out_scene / "rgb"
    depth_out = out_scene / "depth"
    cam_out = out_scene / "cam"
    rgb_out.mkdir(parents=True, exist_ok=True)
    depth_out.mkdir(parents=True, exist_ok=True)
    cam_out.mkdir(parents=True, exist_ok=True)

    written = 0
    for i, (img_png, depth_png) in enumerate(zip(image_pngs, depth_pngs)):
        img_basename = basename_from_image(img_png)
        depth_basename = basename_from_depth(depth_png)
        if img_basename != depth_basename:
            raise RuntimeError(f"Misaligned img/depth basenames at {img_png} vs {depth_png}")
        basename = img_basename

        depth = decode_depth_png(depth_png)
        np.save(depth_out / f"{basename}.npy", depth.astype(np.float32))
        reencode_jpeg(img_png, rgb_out / f"{basename}.jpg", jpeg_quality)
        write_cam_npz(cam_out / f"{basename}.npz", poses[i], INTRINSICS)
        written += 1

    print(f"[{scene_name}] wrote {written} frames")
    return written


def parse_args() -> argparse.Namespace:
    """Build the CLI for the TartanGround preparation script."""
    parser = argparse.ArgumentParser(description="Prepare TartanGround data for cut3r-style training.")
    parser.add_argument(
        "--raw-root",
        default="data/cut3r_data/tartanground/_raw",
        help="Path to raw TartanGround staging data.",
    )
    parser.add_argument(
        "--out-root",
        default="data/cut3r_data/tartanground",
        help="Output directory for the cut3r-style processed scenes.",
    )
    parser.add_argument(
        "--trajectories",
        nargs="+",
        default=[
            "House/Data_omni/P0000",
            "AbandonedFactory2/Data_omni/P0000",
            "SeasideTown/Data_omni/P0002",
            "House/Data_omni/P0001",
            "Sewerage/Data_diff/P1003",
        ],
        help="Trajectory specs as <env>/<Data_xxx>/<P-id>.",
    )
    parser.add_argument("--camera", default="lcam_front")
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument(
        "--cleanup-raw",
        action="store_true",
        help="Delete the raw TartanGround _raw/ staging directory after successful processing.",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for processing one or more TartanGround trajectories."""
    args = parse_args()
    raw_root = Path(args.raw_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    total_frames = 0
    for spec in args.trajectories:
        parts = spec.split("/")
        if len(parts) != 3:
            raise ValueError(f"Bad trajectory spec '{spec}'; expected <env>/<Data_xxx>/<P-id>.")
        env, data_type, traj_id = parts
        frames = process_trajectory(raw_root, env, data_type, traj_id, args.camera, out_root, args.jpeg_quality)
        total_frames += frames

    print(f"Total frames written: {total_frames}")

    if args.cleanup_raw and raw_root.exists():
        print(f"Removing raw staging directory: {raw_root}")
        shutil.rmtree(raw_root)


if __name__ == "__main__":
    main()
