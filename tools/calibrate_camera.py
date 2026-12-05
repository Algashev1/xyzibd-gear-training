"""Reproduce a camera calibration from a checkerboard series and report every fixed parameter."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, required=True, help="folder with calibration frames")
    parser.add_argument("--cols", type=int, default=9, help="inner corners per row")
    parser.add_argument("--rows", type=int, default=6, help="inner corners per column")
    parser.add_argument("--square-mm", type=float, default=25.0)
    parser.add_argument("--out", type=Path, default=Path("calibration.json"))
    parser.add_argument("--max-frames", type=int, default=0)
    args = parser.parse_args()

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-9)
    object_points = np.zeros((args.rows * args.cols, 3), np.float32)
    object_points[:, :2] = np.mgrid[0:args.cols, 0:args.rows].T.reshape(-1, 2) * args.square_mm

    files = sorted(p for p in args.images.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"))
    if args.max_frames:
        files = files[: args.max_frames]
    all_object, all_image, used = [], [], []
    for path in files:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        found, corners = cv2.findChessboardCorners(image, (args.cols, args.rows),
                                                   flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
        if not found:
            continue
        corners = cv2.cornerSubPix(image, corners, (11, 11), (-1, -1), criteria)
        all_object.append(object_points)
        all_image.append(corners)
        used.append(path.name)
    if len(used) < 3:
        raise SystemExit(f"found corners in {len(used)} frames; need at least 3")

    rms, k, dist, rvecs, tvecs = cv2.calibrateCamera(all_object, all_image, image.shape[::-1], None, None)
    per_frame = []
    for i, (obj, img) in enumerate(zip(all_object, all_image)):
        projected, _ = cv2.projectPoints(obj, rvecs[i], tvecs[i], k, dist)
        error = float(np.sqrt(np.mean(np.sum((img.reshape(-1, 2) - projected.reshape(-1, 2)) ** 2, axis=1))))
        per_frame.append({"frame": used[i], "rms_px": round(error, 4)})

    result = {
        "opencv_version": cv2.__version__,
        "call": "cv2.calibrateCamera(object_points, image_points, image_size, None, None)",
        "flags": "default",
        "distortion_model": "k1,k2,p1,p2,k3 (5 coefficients)",
        "termination": {"type": "EPS+MAX_ITER", "max_iter": 100, "eps": 1e-9},
        "corner_subpix": {"window": 11, "zero_zone": -1},
        "pattern": {"inner_cols": args.cols, "inner_rows": args.rows, "square_mm": args.square_mm},
        "frames_found": len(used),
        "frames_total": len(files),
        "image_size": [int(image.shape[1]), int(image.shape[0])],
        "K": k.tolist(),
        "dist": dist.reshape(-1).tolist(),
        "rms_px": float(rms),
        "per_frame": per_frame,
    }
    args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"frames {len(used)}/{len(files)}, rms {rms:.4f} px, K=\n{k}")


if __name__ == "__main__":
    main()
