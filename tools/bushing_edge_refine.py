"""Prototype: refine bushing pose by aligning projected CAD circles with image edges.

Initial pose comes from the keypoint model + PnP. Only the 5 observable parameters are optimized
(axis direction and translation); the rotation about the symmetry axis is unobservable.
"""
import json
import math
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import kp5_real_improved as ev  # noqa: E402

# (radius, height along the model z axis), from the obj_000017 CAD
BOTTOM = [(10.0, 0.5), (16.88, 0.5)]
TOP = [(15.7, 22.35), (27.0, 22.35)]
RIM = [(27.0, 22.35)]
SAMPLES = 72


def tangent_basis(n):
    helper = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    t1 = np.cross(n, helper)
    t1 /= np.linalg.norm(t1)
    return t1, np.cross(n, t1)


def project_circle(camera, n, t, radius, height, pts):
    e1, e2 = tangent_basis(n)
    centre = t + height * n
    circle = (centre[None, :] + radius * (np.cos(pts)[:, None] * e1 + np.sin(pts)[:, None] * e2))
    uv = circle @ camera.T
    uv = uv[:, :2] / np.maximum(uv[:, 2:], 1e-9)
    return uv, circle[:, 2]


def sample_dist(dist, uv, z):
    h, w = dist.shape
    x, y = uv[:, 0], uv[:, 1]
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    dx, dy = x - x0, y - y0
    x0c, y0c = np.clip(x0, 0, w - 2), np.clip(y0, 0, h - 2)
    d = ((1 - dx) * (1 - dy) * dist[y0c, x0c] + (1 - dx) * dy * dist[y0c + 1, x0c]
         + dx * (1 - dy) * dist[y0c, x0c + 1] + dx * dy * dist[y0c + 1, x0c + 1])
    inside = (x >= 0) & (x < w - 1) & (y >= 0) & (y < h - 1) & (z > 0)
    return np.where(inside, d, 1000.0)


def residuals(q, camera, n0, u, v, t0, circles, dist, pts):
    n = n0 + q[0] * u + q[1] * v
    n /= np.linalg.norm(n)
    t = t0 + q[2:]
    out = []
    for radius, height in circles:
        uv, z = project_circle(camera, n, t, radius, height, pts)
        out.append(sample_dist(dist, uv, z))
    return np.concatenate(out)


def axis_error(R, truth):
    Rt = np.asarray(truth["cam_R_m2c"], float).reshape(3, 3)
    z = np.array([0.0, 0.0, 1.0])
    return float(np.degrees(np.arccos(np.clip(np.dot(R @ z, Rt @ z), -1, 1))))


def main():
    spec = json.loads((ROOT / ".tmp/assets/xyzibd-kp5-v1__xyzibd-kp5-v1-metadata/xyzibd_kp5/keypoints.json")
                      .read_text(encoding="utf-8"))["objects"]["17"]["points"]
    P = np.array([p["xyz"] for p in spec], float)
    model = YOLO(str(ROOT / "work/models_final/kp5/obj_000017_y11s_best.pt"))
    scene = ROOT / "work/xyzibd_val/val/000005"
    gt = json.loads((scene / "scene_gt_xyz.json").read_text())
    ginfo = json.loads((scene / "scene_gt_info_xyz.json").read_text())
    cams = json.loads((scene / "scene_camera_xyz.json").read_text())
    rows = {"coarse": [], "refined": [], "refined_flip": []}
    for view in sorted(gt, key=int):
        K = np.asarray(cams[view]["cam_K"], float).reshape(3, 3)
        image = cv2.imdecode(np.fromfile(scene / "gray_xyz" / f"{int(view):06d}.png", dtype=np.uint8),
                             cv2.IMREAD_COLOR)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 40, 120)
        dist = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
        for g, meta in zip(gt[view], ginfo[view], strict=True):
            if g["obj_id"] != 17 or meta["visib_fract"] < 0.1:
                continue
            box = np.asarray(meta["bbox_visib"], float)
            box[2:] += box[:2]
            x0, y0, x1, y1 = ev.crop_bounds(box, image.shape)
            crop = image[y0:y1, x0:x1]
            pred = model.predict([crop], imgsz=256, conf=0.25, device="0", verbose=False)[0]
            if pred.keypoints is None or not len(pred.keypoints.data):
                continue
            k = ev.pick_detection(pred, box, np.array([x0, y0], float), "iou")
            data = pred.keypoints.data[k].cpu().numpy()
            xy = data[:, :2].astype(float) + [x0, y0]
            keep = np.isfinite(data).all(axis=1) & (data[:, 2] >= 0.2)
            pose = ev.solve_pnp(P[keep], xy[keep], K, data[keep, 2], 3.0)
            if pose is None:
                continue
            R0, t0 = pose[0], pose[1]
            rows["coarse"].append(axis_error(R0, g))
            n0 = R0[:, 2].copy()
            u, v = tangent_basis(n0)
            for name, n_use, t_use in (("refined", n0, t0), ("refined_flip", -n0, t0)):
                face = np.dot(n_use, t_use + 0.5 * n_use)
                circles = BOTTOM + RIM if face > 0 else TOP
                pts = np.linspace(0, 2 * np.pi, SAMPLES, endpoint=False)
                q0 = np.zeros(5)
                q0_cost = np.mean(np.minimum(residuals(q0, K, n_use, u, v, t_use, circles, dist, pts), 50.0))
                fit = least_squares(residuals, q0, args=(K, n_use, u, v, t_use, circles, dist, pts),
                                    loss="soft_l1", f_scale=3.0, max_nfev=80, diff_step=1e-3,
                                    x_scale=[0.1, 0.1, 5, 5, 5])
                q1_cost = np.mean(np.minimum(residuals(fit.x, K, n_use, u, v, t_use, circles, dist, pts), 50.0))
                if len(rows[name]) < 3:
                    print(name, "cost", round(q0_cost, 2), "->", round(q1_cost, 2), "daxis", np.round(fit.x, 3))
                n = n_use + fit.x[0] * u + fit.x[1] * v
                n /= np.linalg.norm(n)
                R = np.column_stack(tangent_basis(n) + (n,))
                rows[name].append(axis_error(R, g))
    for name, values in rows.items():
        arr = np.array(values)
        print(f"{name:12s} n={len(arr):4d} rot_med={np.median(arr):.2f}° "
              f"rot_p90={np.percentile(arr, 90):.2f}° precise(<5°)={int((arr < 5).sum())}")


if __name__ == "__main__":
    main()
