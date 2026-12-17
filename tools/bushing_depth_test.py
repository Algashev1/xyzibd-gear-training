"""Evaluate the fixed-window depth refiner for the bushing on real scene 000005."""
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import kp5_real_improved as ev  # noqa: E402


def main():
    with zipfile.ZipFile(ROOT / "downloads/xyzibd/xyzibd_models.zip") as archive:
        info = json.loads(archive.read("models_eval/models_info.json"))
    symmetry = info["17"]
    spec = json.loads((ROOT / ".tmp/assets/xyzibd-kp5-v1__xyzibd-kp5-v1-metadata/xyzibd_kp5/keypoints.json")
                      .read_text(encoding="utf-8"))["objects"]["17"]["points"]
    P = np.array([p["xyz"] for p in spec], float)
    model = YOLO(str(ROOT / "work/models_final/kp5/obj_000017_y11s_best.pt"))
    depth_path = ROOT / "work/runs/depth/part_obj_000017/best.pt"
    if not depth_path.is_file():
        depth_path = ROOT / "work/models_depth_fixed/obj_000017_base/best.pt"
    depth_nets = ev.load_depth([depth_path])
    scene = ROOT / "work/xyzibd_val/val/000005"
    gt = json.loads((scene / "scene_gt_xyz.json").read_text())
    ginfo = json.loads((scene / "scene_gt_info_xyz.json").read_text())
    cams = json.loads((scene / "scene_camera_xyz.json").read_text())
    rows = {"baseline": [], "fused": []}
    zerrs = []
    for view in sorted(gt, key=int):
        K = np.asarray(cams[view]["cam_K"], float).reshape(3, 3)
        image = cv2.imdecode(np.fromfile(scene / "gray_xyz" / f"{int(view):06d}.png", dtype=np.uint8),
                             cv2.IMREAD_COLOR)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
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
            rows["baseline"].append(ev.errors(pose[:2], g, symmetry))
            znet = ev.depth_predict(depth_nets, gray, [box], K)[0]
            zerrs.append(abs(float(znet) - float(np.asarray(g["cam_t_m2c"])[2])))
            rows["fused"].append(ev.errors(ev.fuse_pose(pose, znet)[:2], g, symmetry))
    for name, values in rows.items():
        arr = np.array(values)
        precise = int(np.sum((arr[:, 0] < 5) & (arr[:, 1] < 5)))
        print(f"{name:9s} n={len(arr):4d} precise={precise:3d} trans_med={np.median(arr[:, 0]):.2f}mm "
              f"rot_med={np.median(arr[:, 1]):.2f}°")
    print("znet |error| median", round(float(np.median(zerrs)), 2),
          "p90", round(float(np.percentile(zerrs, 90)), 2))


if __name__ == "__main__":
    main()
