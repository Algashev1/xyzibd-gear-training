"""Oracle 2: fit the flange circle inside the bushing amodal-mask contour with RANSAC ellipses."""
import argparse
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
from bushing_mask_oracle import ellipse_pose  # noqa: E402


def ellipse_distance(ellipse, points):
    (cx, cy), (w, h), angle = ellipse
    a, b = w / 2, h / 2
    if a < 1 or b < 1:
        return np.full(len(points), 1e6)
    ang = math.radians(angle)
    c, s = math.cos(ang), math.sin(ang)
    dx = points[:, 0] - cx
    dy = points[:, 1] - cy
    x = dx * c + dy * s
    y = -dx * s + dy * c
    rho = np.sqrt((x / a) ** 2 + (y / b) ** 2)
    return np.abs(rho - 1.0) * math.sqrt(a * b)


def ransac_ellipse(points, iterations=200, thr=2.0, rng=None):
    if rng is None:
        rng = np.random.default_rng(0)
    best = None
    n = len(points)
    for _ in range(iterations):
        idx = rng.choice(n, 5, replace=False)
        try:
            e = cv2.fitEllipse(points[idx])
        except cv2.error:
            continue
        (cx, cy), (w, h), angle = e
        if w > 1000 or h > 1000 or min(w, h) < 8:
            continue
        d = ellipse_distance(e, points)
        inl = d < thr
        count = int(inl.sum())
        area = math.pi * w * h / 4
        if best is None or (count, area) > (best[0], best[1]):
            best = (count, area, e, inl)
    if best is None or best[0] < 20:
        return None, None
    inl = best[3]
    e = cv2.fitEllipse(points[inl])
    return e, int(inl.sum()) / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    with zipfile.ZipFile(ROOT / "downloads/xyzibd/xyzibd_models.zip") as archive:
        symmetry = json.loads(archive.read("models_eval/models_info.json"))["17"]
    scene = ROOT / "work/xyzibd_val/val/000005"
    gt = json.loads((scene / "scene_gt_xyz.json").read_text())
    ginfo = json.loads((scene / "scene_gt_info_xyz.json").read_text())
    cams = json.loads((scene / "scene_camera_xyz.json").read_text())
    rows = {"oracle_sign": [], "plus_sign": []}
    total = 0
    rng = np.random.default_rng(1)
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
            contour = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
            if len(contour) < 30:
                continue
            ellipse, ratio_in = ransac_ellipse(contour, iterations=200, thr=2.0, rng=rng)
            if ellipse is None:
                continue
            Rt = np.asarray(g["cam_R_m2c"], float).reshape(3, 3)
            for name, hint in (("oracle_sign", Rt[:, 2]), ("plus_sign", np.array([0.0, 0.0, 1.0]))):
                R, t = ellipse_pose(K, ellipse, 27.0, 22.35, hint)
                rows[name].append(ev.errors((R, t), g, symmetry))
            total += 1
            if a.limit and total >= a.limit:
                break
        if a.limit and total >= a.limit:
            break
    for name, values in rows.items():
        arr = np.array(values)
        precise = int(np.sum((arr[:, 0] < 5) & (arr[:, 1] < 5)))
        print(f"{name:12s} n={len(arr):4d} precise={precise:3d} trans_med={np.median(arr[:, 0]):.2f} "
              f"rot_med={np.median(arr[:, 1]):.2f} rot_p90={np.percentile(arr[:, 1], 90):.2f}")


if __name__ == "__main__":
    main()
