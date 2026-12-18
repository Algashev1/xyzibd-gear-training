"""Oracle test: bushing pose from the outer contour of the GT amodal mask (mask_xyz).

The outer silhouette of the bushing is the flange circle (radius 27, height 22.35 in the model).
Fitting an ellipse to it should give the axis and translation if the mask is good.
"""
import json
import math
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import kp5_real_improved as ev  # noqa: E402


def tangent_basis(n):
    helper = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    t1 = np.cross(n, helper)
    t1 /= np.linalg.norm(t1)
    return t1, np.cross(n, t1)


def ellipse_pose(K, ellipse, radius, height, sign_hint):
    (cx, cy), (w, h), angle = ellipse
    a, b = w / 2, h / 2
    if a >= b:
        major_dir = math.radians(angle)
        ratio = b / a
    else:
        major_dir = math.radians(angle + 90)
        ratio = a / b
    minor_dir = major_dir + math.pi / 2
    ray = np.linalg.solve(K, np.r_[cx, cy, 1.0])
    v = ray / np.linalg.norm(ray)
    m3 = np.linalg.solve(K, np.r_[math.cos(minor_dir), math.sin(minor_dir), 0.0])
    m = m3 - v * np.dot(m3, v)
    m /= np.linalg.norm(m)
    cos_t = np.clip(ratio, 0.0, 1.0)
    sin_t = math.sqrt(max(0.0, 1 - cos_t ** 2))
    n = cos_t * v + sin_t * m
    if np.dot(n, sign_hint) < 0:
        n = cos_t * v - sin_t * m
    major_full = 2 * max(a, b)
    z = 2 * K[0, 0] * radius / major_full
    C = ray * (z / ray[2])
    t = C - height * n
    R = np.column_stack(tangent_basis(n) + (n,))
    return R, t


def main():
    with zipfile.ZipFile(ROOT / "downloads/xyzibd/xyzibd_models.zip") as archive:
        symmetry = json.loads(archive.read("models_eval/models_info.json"))["17"]
    scene = ROOT / "work/xyzibd_val/val/000005"
    gt = json.loads((scene / "scene_gt_xyz.json").read_text())
    ginfo = json.loads((scene / "scene_gt_info_xyz.json").read_text())
    cams = json.loads((scene / "scene_camera_xyz.json").read_text())
    rows = {"oracle_sign": [], "plus_sign": [], "minus_sign": []}
    for view in sorted(gt, key=int):
        K = np.asarray(cams[view]["cam_K"], float).reshape(3, 3)
        for idx, (g, meta) in enumerate(zip(gt[view], ginfo[view], strict=True)):
            if g["obj_id"] != 17 or meta["visib_fract"] < 0.1:
                continue
            path = scene / "mask_xyz" / f"{int(view):06d}_{idx:06d}.png"
            mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                continue
            contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not contours:
                continue
            contour = max(contours, key=cv2.contourArea)
            if len(contour) < 5:
                continue
            ellipse = cv2.fitEllipse(contour)
            Rt = np.asarray(g["cam_R_m2c"], float).reshape(3, 3)
            axis_gt = Rt[:, 2]
            for name, hint in (("oracle_sign", axis_gt), ("plus_sign", np.array([0.0, 0.0, 1.0])),
                               ("minus_sign", np.array([0.0, 0.0, -1.0]))):
                R, t = ellipse_pose(K, ellipse, 27.0, 22.35, hint)
                rows[name].append(ev.errors((R, t), g, symmetry))
    for name, values in rows.items():
        arr = np.array(values)
        precise = int(np.sum((arr[:, 0] < 5) & (arr[:, 1] < 5)))
        print(f"{name:12s} n={len(arr):4d} precise={precise:3d} trans_med={np.median(arr[:, 0]):.2f} "
              f"rot_med={np.median(arr[:, 1]):.2f} rot_p90={np.percentile(arr[:, 1], 90):.2f}")


if __name__ == "__main__":
    main()
