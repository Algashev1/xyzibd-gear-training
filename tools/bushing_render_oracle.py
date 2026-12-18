"""Oracle: recover bushing pose by matching the rendered CAD silhouette to a GT mask.

Tests the feasibility of a segmentation-based pose solver: 5-DoF (axis + translation)
optimization against mask_xyz / mask_visib_xyz of real scene 000005.
"""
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


def iou(a, b):
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter) / max(int(union), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=30)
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
    rows = {"gt_iou": [], "perturbed_init": [], "perturbed_opt": []}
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
            gt_mask = cv2.resize(mask[y0:y0 + side, x0:x0 + side], (a.size, a.size),
                                 interpolation=cv2.INTER_NEAREST) > 0
            s = a.size / side
            K = K0.copy()
            K[0, 0] *= s; K[1, 1] *= s
            K[0, 2] = (K[0, 2] - x0) * s; K[1, 2] = (K[1, 2] - y0) * s
            R_gt = np.asarray(g["cam_R_m2c"], float).reshape(3, 3)
            t_gt = np.asarray(g["cam_t_m2c"], float)
            rows["gt_iou"].append(iou(render_mask(V, F, R_gt, t_gt, K, a.size), gt_mask))
            # perturbed initial pose: 20 degrees axis tilt + 50 mm translation
            n0 = R_gt[:, 2]
            u, v = tangent_basis(n0)
            angle = math.radians(20.0)
            d = rng.normal(size=2); d /= np.linalg.norm(d)
            n_init = math.cos(angle) * n0 + math.sin(angle) * (d[0] * u + d[1] * v)
            R_init = np.column_stack(tangent_basis(n_init) + (n_init,))
            off = rng.normal(size=3); off /= np.linalg.norm(off)
            t_init = t_gt + off * 50.0
            u2, v2 = tangent_basis(n_init)

            def pose(q):
                n = n_init + q[0] * u2 + q[1] * v2
                n = n / np.linalg.norm(n)
                t = t_init + q[2:]
                R = np.column_stack(tangent_basis(n) + (n,))
                return R, t

            def obj(q):
                R, t = pose(q)
                return 1.0 - iou(render_mask(V, F, R, t, K, a.size), gt_mask)

            rows["perturbed_init"].append(obj(np.zeros(5)))
            fit = minimize(obj, np.zeros(5), method="Powell",
                           bounds=[(-1.0, 1.0), (-1.0, 1.0), (-150, 150), (-150, 150), (-150, 150)],
                           options={"maxiter": 60, "xtol": 1e-3, "ftol": 1e-4})
            R_est, t_est = pose(fit.x)
            n_est = R_est[:, 2]
            ang = math.degrees(math.acos(np.clip(np.dot(n_est, R_gt[:, 2]), -1, 1)))
            rows["perturbed_opt"].append((float(np.linalg.norm(t_est - t_gt)), ang, float(1 - fit.fun)))
            count += 1
            if count >= a.limit:
                break
        if count >= a.limit:
            break
    arr = np.array(rows["perturbed_opt"])
    print("n", len(arr))
    print("gt mask IoU median", round(float(np.median(rows["gt_iou"])), 3))
    print("perturbed init IoU median", round(float(np.median(rows["perturbed_init"])), 3))
    print("after opt trans median", round(float(np.median(arr[:, 0])), 2),
          "rot median", round(float(np.median(arr[:, 1])), 2),
          "rot p90", round(float(np.percentile(arr[:, 1], 90)), 2),
          "precise", int(np.sum((arr[:, 0] < 5) & (arr[:, 1] < 5))), "/", len(arr),
          "IoU median", round(float(np.median(1 - arr[:, 2])), 3))


if __name__ == "__main__":
    main()
