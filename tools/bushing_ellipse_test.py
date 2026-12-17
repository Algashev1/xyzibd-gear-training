"""Prototype: bushing axis/translation from the ellipse of the visible face circle."""
import json
import math
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import kp5_real_improved as ev  # noqa: E402

BOTTOM = (16.88, 0.5)
TOP = (27.0, 22.35)


def tangent_basis(n):
    helper = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    t1 = np.cross(n, helper)
    t1 /= np.linalg.norm(t1)
    return t1, np.cross(n, t1)


def circle_points(K, R, t, radius, height, samples=144):
    n = R[:, 2]
    e1, e2 = tangent_basis(n)
    centre = t + height * n
    pts = centre[None, :] + radius * (np.cos(np.linspace(0, 2 * np.pi, samples, endpoint=False))[:, None] * e1
                                     + np.sin(np.linspace(0, 2 * np.pi, samples, endpoint=False))[:, None] * e2)
    uv = pts @ K.T
    return uv[:, :2] / uv[:, 2:]


def ellipse_residual(params, xy):
    cx, cy, a, b, theta = params
    c, s = math.cos(theta), math.sin(theta)
    x = (xy[:, 0] - cx) * c + (xy[:, 1] - cy) * s
    y = -(xy[:, 0] - cx) * s + (xy[:, 1] - cy) * c
    return (x / a) ** 2 + (y / b) ** 2 - 1.0


def fit_ellipse_robust(xy):
    xy = np.asarray(xy, np.float32)
    if len(xy) < 20:
        return None
    ellipse = cv2.fitEllipse(xy)
    for _ in range(4):
        (cx, cy), (w, h), angle = ellipse
        angle_rad = math.radians(angle)
        c, s = math.cos(angle_rad), math.sin(angle_rad)
        x = (xy[:, 0] - cx) * c + (xy[:, 1] - cy) * s
        y = -(xy[:, 0] - cx) * s + (xy[:, 1] - cy) * c
        rho = np.sqrt((x / (w / 2)) ** 2 + (y / (h / 2)) ** 2)
        keep = np.abs(rho - 1.0) < 0.08
        if keep.sum() < 20:
            break
        ellipse = cv2.fitEllipse(xy[keep])
    (cx, cy), (w, h), angle = ellipse
    return float(cx), float(cy), float(w) / 2, float(h) / 2, angle


def ellipse_to_axis(K, ellipse, coarse_n):
    cx, cy, a, b, angle = ellipse  # a,b are semi-axes, angle is the direction of the first axis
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
    cos_tilt = np.clip(ratio, 0.0, 1.0)
    sin_tilt = math.sqrt(max(0.0, 1 - cos_tilt ** 2))
    n = cos_tilt * v + sin_tilt * m
    if np.dot(n, coarse_n) < 0:
        n = cos_tilt * v - sin_tilt * m
    return n


def main():
    spec = json.loads((ROOT / ".tmp/assets/xyzibd-kp5-v1__xyzibd-kp5-v1-metadata/xyzibd_kp5/keypoints.json")
                      .read_text(encoding="utf-8"))["objects"]["17"]["points"]
    P = np.array([p["xyz"] for p in spec], float)
    model = YOLO(str(ROOT / "work/models_final/kp5/obj_000017_y11s_best.pt"))
    with zipfile.ZipFile(ROOT / "downloads/xyzibd/xyzibd_models.zip") as archive:
        symmetry = json.loads(archive.read("models_eval/models_info.json"))["17"]
    scene = ROOT / "work/xyzibd_val/val/000005"
    gt = json.loads((scene / "scene_gt_xyz.json").read_text())
    ginfo = json.loads((scene / "scene_gt_info_xyz.json").read_text())
    cams = json.loads((scene / "scene_camera_xyz.json").read_text())
    base, ell = [], []
    zerr = []
    for view in sorted(gt, key=int):
        K = np.asarray(cams[view]["cam_K"], float).reshape(3, 3)
        image = cv2.imdecode(np.fromfile(scene / "gray_xyz" / f"{int(view):06d}.png", dtype=np.uint8),
                             cv2.IMREAD_COLOR)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 40, 120)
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
            pose = ev.solve_pnp(P[keep], xy[keep], K, data[keep, 2], 1.0)
            if pose is None:
                continue
            R0, t0 = pose[0], pose[1]
            n_coarse = R0[:, 2]
            rt = np.asarray(g["cam_R_m2c"], float).reshape(3, 3)
            tt = np.asarray(g["cam_t_m2c"], float)
            if np.degrees(np.arccos(np.clip(np.dot(n_coarse, rt[:, 2]), -1, 1))) > 30:
                continue
            bottom_visible = np.dot(n_coarse, t0 + 0.5 * n_coarse) > 0
            radius, height = BOTTOM if bottom_visible else TOP
            curve = circle_points(K, R0, t0, radius, height)
            mask = np.zeros(gray.shape, np.uint8)
            for p in curve.astype(int):
                if 0 <= p[0] < gray.shape[1] and 0 <= p[1] < gray.shape[0]:
                    mask[p[1], p[0]] = 255
            mask = cv2.dilate(mask, np.ones((13, 13), np.uint8))
            edge_points = np.column_stack(np.where((edges > 0) & (mask > 0)))[:, ::-1].astype(np.float32)
            ellipse = fit_ellipse_robust(edge_points)
            if ellipse is None:
                continue
            n_est = ellipse_to_axis(K, ellipse, n_coarse)
            cx, cy, a, b, angle = ellipse
            # depth from the major axis: full major = 2*max(a,b) pixels
            z = 2 * K[0, 0] * radius / (2 * max(a, b))
            ray = np.linalg.solve(K, np.r_[cx, cy, 1.0])
            C = ray * (z / ray[2])
            t_est = C - height * n_est
            R_est = np.column_stack(tangent_basis(n_est) + (n_est,))
            base.append(ev.errors((R0, t0), g, symmetry))
            ell.append(ev.errors((R_est, t_est), g, symmetry))
            zerr.append(abs(float(t_est[2]) - float(tt[2])))
    for name, rows in (("baseline", base), ("ellipse", ell)):
        arr = np.array(rows)
        print(f"{name:9s} n={len(arr):4d} precise={int(np.sum((arr[:,0]<5)&(arr[:,1]<5))):3d} "
              f"trans_med={np.median(arr[:,0]):.2f}mm rot_med={np.median(arr[:,1]):.2f}°")
    if zerr:
        print("ellipse Z |error| median", round(float(np.median(zerr)), 2), "p90", round(float(np.percentile(zerr, 90)), 2))


if __name__ == "__main__":
    main()
