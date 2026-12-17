"""Prototype: estimate bushing pose from the visible bottom keypoints with planar PnP (IPPE)."""
import json
import os
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import kp5_real_improved as ev  # noqa: E402


def axis_error(pose, truth):
    R, t = pose[0], pose[1]
    Rt = np.asarray(truth["cam_R_m2c"], float).reshape(3, 3)
    tt = np.asarray(truth["cam_t_m2c"], float)
    z = np.array([0.0, 0.0, 1.0])
    ang = np.degrees(np.arccos(np.clip(np.dot(R @ z, Rt @ z), -1, 1)))
    return float(np.linalg.norm(t - tt)), ang


def main():
    with zipfile.ZipFile(ROOT / "downloads/xyzibd/xyzibd_models.zip") as archive:
        info = json.loads(archive.read("models_eval/models_info.json"))
    symmetry = info["17"]
    spec = json.loads((ROOT / ".tmp/assets/xyzibd-kp5-v1__xyzibd-kp5-v1-metadata/xyzibd_kp5/keypoints.json")
                      .read_text(encoding="utf-8"))["objects"]["17"]["points"]
    P = np.array([p["xyz"] for p in spec], float)
    bottom = np.arange(6, 12)
    model = YOLO(str(ROOT / "work/models_final/kp5/obj_000017_y11s_best.pt"))
    scene = ROOT / "work/xyzibd_val/val/000005"
    gt = json.loads((scene / "scene_gt_xyz.json").read_text())
    ginfo = json.loads((scene / "scene_gt_info_xyz.json").read_text())
    cams = json.loads((scene / "scene_camera_xyz.json").read_text())
    results = {name: [] for name in ("full", "bottom_epnp", "ippe_reproj", "ippe_facing",
                                     "ippe_gt_oracle", "bottom_plus_top")}
    for view in sorted(gt, key=int):
        K = np.asarray(cams[view]["cam_K"], float).reshape(3, 3)
        image = cv2.imdecode(np.fromfile(scene / "gray_xyz" / f"{int(view):06d}.png", dtype=np.uint8),
                             cv2.IMREAD_COLOR)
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
            keep = np.isfinite(data).all(axis=1) & (data[:, 2] >= float(os.environ.get("KPTH", "0.2")))
            if keep.sum() >= 4:
                pose = ev.solve_pnp(P[keep], xy[keep], K, data[keep, 2], 3.0)
                if pose is not None:
                    results["full"].append(axis_error(pose, g))
            kb = keep & (np.arange(len(P)) >= 6)
            if kb.sum() >= 4:
                pose = ev.solve_pnp(P[kb], xy[kb], K, data[kb, 2], 3.0)
                if pose is not None:
                    results["bottom_epnp"].append(axis_error(pose, g))
            kb2 = keep & ((np.arange(len(P)) >= 6) | (data[:, 2] >= 0.5))
            if kb2.sum() >= 4:
                pose = ev.solve_pnp(P[kb2], xy[kb2], K, data[kb2, 2], 3.0)
                if pose is not None:
                    results["bottom_plus_top"].append(axis_error(pose, g))
            if kb.sum() < 4:
                continue
            ok, rvecs, tvecs, reproj = cv2.solvePnPGeneric(P[kb], xy[kb].astype(np.float64), K, None,
                                                           flags=cv2.SOLVEPNP_IPPE)
            if not ok or rvecs is None:
                continue
            sols = []
            for rv, tv, er in zip(rvecs, tvecs, np.ravel(reproj)):
                R = cv2.Rodrigues(rv)[0]
                sols.append(((R, tv.ravel()), float(er)))
            best = min(sols, key=lambda s: s[1])
            results["ippe_reproj"].append(axis_error(best[0], g))
            facing = [s for s in sols if (s[0][0] @ np.array([0, 0, 1.]))[2] > 0]
            if facing:
                results["ippe_facing"].append(axis_error(min(facing, key=lambda s: s[1])[0], g))
            oracle = min(sols, key=lambda s: axis_error(s[0], g)[1])
            results["ippe_gt_oracle"].append(axis_error(oracle[0], g))
    for name, rows in results.items():
        if not rows:
            print(name, "no poses")
            continue
        arr = np.array(rows)
        precise = int(np.sum((arr[:, 0] < 5) & (arr[:, 1] < 5)))
        print(f"{name:16s} n={len(rows):4d} precise={precise:3d} "
              f"trans_med={np.median(arr[:, 0]):.2f}mm rot_med={np.median(arr[:, 1]):.2f}° "
              f"rot_p90={np.percentile(arr[:, 1], 90):.2f}°")


if __name__ == "__main__":
    main()
