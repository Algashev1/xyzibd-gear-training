"""Smoke test: published detector + current pose checkpoint on a real XYZ-IBD frame, with PnP error."""
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
scene = ROOT / "work/xyzibd_val/val/000010"
frame = scene / "gray_xyz/000000.png"
K = np.array(json.loads((scene / "scene_camera_xyz.json").read_text())["0"]["cam_K"], float).reshape(3, 3)
gt = json.loads((scene / "scene_gt_xyz.json").read_text())["0"]
info = json.loads((scene / "scene_gt_info_xyz.json").read_text())["0"]
P = np.array([[31.91648660376034, 13.220241614576738, 13.62], [13.220248323226688, 31.91650279987403, 13.62],
              [-13.220241616012085, 31.916486607225583, 13.62], [-31.91644787152675, 13.220225571160286, 13.62],
              [-31.916464939039585, -13.22023264075557, 13.62], [-13.22025076087766, -31.9165086848841, 13.62],
              [13.220328819937604, -31.916697136125237, 13.62], [31.916706913184246, -13.220332869728027, 13.62],
              [30.69792497783627, 12.715496862531577, -16.0], [12.71748669589263, 30.702728860523383, -16.0],
              [-12.717137241056099, 30.7018852019176, -16.0], [-30.702306449604748, 12.717311727561238, -16.0],
              [-30.70079936203186, -12.716687471448855, -16.0], [-12.717897040924704, -30.7037195210651, -16.0],
              [12.715618044007233, -30.698217535798282, -16.0], [30.70230644960475, -12.717311727561228, -16.0]])
det = YOLO(str(ROOT / "models/detect_yolo11s_parts15_best.pt"))
kpm = YOLO(str(ROOT / "work/runs/kp5/obj_000002_y11s/weights/best.pt"))
img = cv2.imread(str(frame))
boxes = det.predict(img, imgsz=512, conf=0.25, device="cpu", verbose=False)[0].boxes
gear_cls = [k for k, v in det.names.items() if v == "obj_000002"][0]
sel = boxes.cls.numpy() == gear_cls
xyxy = boxes.xyxy.numpy()[sel]
conf = boxes.conf.numpy()[sel]
print("detected gears:", len(xyxy), "conf", np.round(conf, 3).tolist())
if not len(xyxy):
    sys.exit(1)
b = xyxy[0]
pad = 0.08 * (b[2:] - b[:2])
x0, y0 = np.maximum(0, np.floor(b[:2] - pad)).astype(int)
x1, y1 = np.minimum(img.shape[1::-1], np.ceil(b[2:] + pad)).astype(int)
crop = img[y0:y1, x0:x1]
r = kpm.predict(crop, imgsz=256, conf=0.25, device="cpu", verbose=False)[0]
kp = r.keypoints.data[0].numpy()
print("keypoints array:", kp.shape, "conf>=0.2:", int((kp[:, 2] >= 0.2).sum()))
xy = kp[:, :2] + [x0, y0]
keep = kp[:, 2] >= 0.2
ok, rv, tv, inl = cv2.solvePnPRansac(P[keep].astype(np.float64), xy[keep].astype(np.float64), K, None,
                                     iterationsCount=300, reprojectionError=3.0, confidence=0.995,
                                     flags=cv2.SOLVEPNP_EPNP)
print("pnp ok:", ok, "inliers:", None if inl is None else len(inl))
g = gt[0]
R0 = np.array(g["cam_R_m2c"]).reshape(3, 3)
t0 = np.array(g["cam_t_m2c"], float)
if ok and inl is not None:
    R, _ = cv2.Rodrigues(rv)
    t = tv.ravel()
    err = np.linalg.norm(t - t0)
    cos = (np.trace(R.T @ R0) - 1) / 2
    print(f"translation error {err:.2f} mm, rotation error {math.degrees(math.acos(np.clip(cos, -1, 1))):.2f} deg")
