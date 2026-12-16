"""Compare gear boxes of two detectors against GT visible boxes on real XYZ-IBD frames."""
import json
from pathlib import Path

import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
scene = ROOT / "work/xyzibd_val/val/000010"
gt = json.loads((scene / "scene_gt_xyz.json").read_text())
info = json.loads((scene / "scene_gt_info_xyz.json").read_text())


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


for name, path, gear_cls in (("ours_parts15", ROOT / "work/models_detect/detect_yolo11s_parts15_v2_best.pt", None),
                             ("published_gear", ROOT / "models/detect_yolo11s_v2_best.pt", None)):
    model = YOLO(str(path))
    cls = [k for k, v in model.names.items() if v == "obj_000002"][0]
    ious, missed = [], 0
    for view in [str(v) for v in range(10)]:
        img_path = scene / "gray_xyz" / f"{int(view):06d}.png"
        import cv2
        img = cv2.imread(str(img_path))
        boxes = model.predict(img, imgsz=512, conf=0.5, device="cpu", verbose=False)[0].boxes
        sel = boxes.cls.numpy() == cls
        pred = boxes.xyxy.numpy()[sel]
        gts = []
        for g, i in zip(gt[view], info[view], strict=True):
            if g["obj_id"] != 2 or i["visib_fract"] < 0.1:
                continue
            x, y, w, h = i["bbox_visib"]
            gts.append([x, y, x + w, y + h])
        for b in gts:
            best = max([iou(b, p) for p in pred], default=0)
            ious.append(best)
            missed += best < 0.5
    print(f"{name}: GT {len(ious)}, mean IoU {np.mean(ious):.3f}, median {np.median(ious):.3f}, "
          f"IoU>=0.5 {np.mean(np.array(ious) >= 0.5):.3f}, missed {missed}")
