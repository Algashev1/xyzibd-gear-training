"""Chamfer-contour oracle: optimize the bushing pose by matching the rendered CAD outer contour
to the GT amodal mask contour."""
import argparse
import io
import json
import math
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / ".tmp/assets/xyzibd-kp5-v1__xyzibd-kp5-v1-code/source"))
from gear_training import render_dataset as render  # noqa: E402
from bushing_mask_oracle import tangent_basis  # noqa: E402


def load_mesh():
    with zipfile.ZipFile(ROOT / "downloads/xyzibd/xyzibd_models.zip") as z:
        data = z.read("models/obj_000017.ply")
    mesh = trimesh.load(io.BytesIO(data), file_type="ply", process=False)
    return np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int32)


def render_mask(V, F, R, t, K, size):
    P = V @ R.T + t
    uv = P @ K.T
    uv = uv[:, :2] / uv[:, 2:]
    depths, _ = render.rasterize(uv.astype(np.float32), P[:, 2].astype(np.float32), F,
                                 np.zeros(len(F), np.uint8), size, size, 0, 0)
    return np.isfinite(depths)


def outer_contour(mask):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.zeros((0, 2), np.float32)
    c = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
    return c


def dist_transform(contour, size):
    canvas = np.ones((size, size), np.uint8)
    cv2.polylines(canvas, [contour.astype(np.int32)], True, 0, 1)
    return cv2.distanceTransform(canvas, cv2.DIST_L2, 3)


def chamfer(mask, gt_contour, gt_dist, size):
    c = outer_contour(mask)
    if len(c) < 3:
        return 1e3
    d_render = dist_transform(c, size)
    # sample every 3rd contour point
    c_gt = gt_contour[::3]
    c_r = c[::3]
    d_r_to_gt = []
    for x, y in c_gt:
        xi, yi = int(round(x)), int(round(y))
        if 0 <= xi < size and 0 <= yi < size:
            d_r_to_gt.append(d_render[yi, xi])
    d_r_to_gt = np.array(d_r_to_gt) if d_r_to_gt else np.array([1e3])
    d_gt_to_r = []
    for x, y in c_r:
        xi, yi = int(round(x)), int(round(y))
        if 0 <= xi < size and 0 <= yi < size:
            d_gt_to_r.append(gt_dist[yi, xi])
    d_gt_to_r = np.array(d_gt_to_r) if d_gt_to_r else np.array([1e3])
    return float(np.mean(np.minimum(d_gt_to_r, 50)) + np.mean(np.minimum(d_r_to_gt, 50)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--scene", default="000005")
    ap.add_argument("--mask-type", default="mask_xyz")
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    V, F = load_mesh()
    scene = ROOT / "work/xyzibd_val/val" / a.scene
    gt = json.loads((scene / "scene_gt_xyz.json").read_text())
    ginfo = json.loads((scene / "scene_gt_info_xyz.json").read_text())
    cams = json.loads((scene / "scene_camera_xyz.json").read_text())
    rows = []
    count = 0
    for view in sorted(gt, key=int):
        K0 = np.asarray(cams[view]["cam_K"], float).reshape(3, 3)
        for idx, (g, meta) in enumerate(zip(gt[view], ginfo[view], strict=True)):
            if g["obj_id"] != 17 or meta["visib_fract"] < 0.1:
                continue
            mask = cv2.imread(str(scene / a.mask_type / f"{int(view):06d}_{idx:06d}.png"), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                continue
            ys, xs = np.where(mask > 0)
            if not len(xs):
                continue
            cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
            side = int(min(512, max(64, 1.8 * max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1))))
            x0 = int(np.clip(cx - side / 2, 0, max(mask.shape[1] - side, 0)))
            y0 = int(np.clip(cy - side / 2, 0, max(mask.shape[0] - side, 0)))
            gt_mask = cv2.resize(mask[y0:y0 + side, x0:x0 + side], (a.size, a.size), interpolation=cv2.INTER_NEAREST) > 0
            s = a.size / side
            K = K0.copy()
            K[0, 0] *= s; K[1, 1] *= s
            K[0, 2] = (K[0, 2] - x0) * s; K[1, 2] = (K[1, 2] - y0) * s
            R_gt = np.asarray(g["cam_R_m2c"], float).reshape(3, 3)
            t_gt = np.asarray(g["cam_t_m2c"], float)
            gt_contour = outer_contour(gt_mask)
            gt_dist = dist_transform(gt_contour, a.size)
            n0 = R_gt[:, 2]
            u, v = tangent_basis(n0)
            angle = math.radians(20.0)
            d = rng.normal(size=2); d /= np.linalg.norm(d)
            n_init = math.cos(angle) * n0 + math.sin(angle) * (d[0] * u + d[1] * v)
            off = rng.normal(size=3); off /= np.linalg.norm(off)
            t_init = t_gt + off * 50.0
            u2, v2 = tangent_basis(n_init)

            def pose(q):
                n = n_init + q[0] * u2 + q[1] * v2
                n = n / np.linalg.norm(n)
                t = t_init + q[2:]
                return np.column_stack(tangent_basis(n) + (n,)), t

            def obj(q):
                R, t = pose(q)
                return chamfer(render_mask(V, F, R, t, K, a.size), gt_contour, gt_dist, a.size)

            fit = minimize(obj, np.zeros(5), method="Powell",
                           bounds=[(-1.0, 1.0), (-1.0, 1.0), (-150, 150), (-150, 150), (-150, 150)],
                           options={"maxiter": 60, "xtol": 1e-3, "ftol": 1e-4})
            R_est, t_est = pose(fit.x)
            ang = math.degrees(math.acos(np.clip(np.dot(R_est[:, 2], R_gt[:, 2]), -1, 1)))
            rows.append((float(np.linalg.norm(t_est - t_gt)), ang, float(fit.fun)))
            count += 1
            if count >= a.limit:
                break
        if count >= a.limit:
            break
    arr = np.array(rows)
    print("n", len(arr))
    print("chamfer final median", round(float(np.median(arr[:, 2])), 2))
    print("after opt trans median", round(float(np.median(arr[:, 0])), 2),
          "rot median", round(float(np.median(arr[:, 1])), 2),
          "rot p90", round(float(np.percentile(arr[:, 1], 90)), 2),
          "precise", int(np.sum((arr[:, 0] < 5) & (arr[:, 1] < 5))), "/", len(arr))


if __name__ == "__main__":
    main()
