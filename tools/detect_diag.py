"""Diagnose the parts detector on the five XYZ-IBD evaluation scenes."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(r"C:\Users\Algashev\Documents\GitHub\xyzibd-gear-training")
VAL = ROOT / "datasets_xyzibd" / "xyzibd_val" / "val"
SCENES = ["000000", "000005", "000010", "000020", "000040"]
WEIGHTS = ROOT / "models" / "detect_yolo11s_parts15_v2_best.pt"


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / area if area > 0 else 0.0


def main():
    imgsz = int(sys.argv[1]) if len(sys.argv) > 1 else 512
    conf = float(sys.argv[2]) if len(sys.argv) > 2 else 0.05
    model = YOLO(str(WEIGHTS))
    class_map = {int(k): int(v.split("_")[-1]) for k, v in model.names.items()}
    stats = defaultdict(lambda: {"gt": 0, "hit": defaultdict(int), "scores": [], "sizes": []})
    for scene in SCENES:
        gt_info = json.loads((VAL / scene / "scene_gt_info_xyz.json").read_text())
        gt_pose = json.loads((VAL / scene / "scene_gt_xyz.json").read_text())
        for im_id, boxes in gt_info.items():
            image = cv2.imread(str(VAL / scene / "gray_xyz" / f"{int(im_id):06d}.png"), cv2.IMREAD_GRAYSCALE)
            if image is None:
                continue
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            pred = model.predict(image, imgsz=imgsz, conf=conf, verbose=False)[0]
            rows = []
            if pred.boxes is not None and len(pred.boxes):
                xyxy = pred.boxes.xyxy.cpu().numpy()
                cls = pred.boxes.cls.cpu().numpy().astype(int)
                sc = pred.boxes.conf.cpu().numpy()
                rows = [(xyxy[i], class_map[int(cls[i])], float(sc[i])) for i in range(len(xyxy))]
            for g, pose in zip(boxes, gt_pose[im_id]):
                obj = int(pose["obj_id"])
                x, y, w, h = g["bbox_visib"]
                if w <= 0 or h <= 0:
                    continue
                gt_box = (x, y, x + w, y + h)
                stats[obj]["gt"] += 1
                stats[obj]["sizes"].append(max(w, h))
                best = None
                for box, c, s in rows:
                    if c != obj:
                        continue
                    value = iou(gt_box, tuple(box))
                    if best is None or value > best[0]:
                        best = (value, s)
                if best:
                    stats[obj]["scores"].append(best[1])
                    for thr in (0.25, 0.5):
                        if best[0] >= thr:
                            stats[obj]["hit"][thr] += 1
    print(f"imgsz={imgsz} conf={conf}")
    for obj in sorted(stats):
        s = stats[obj]
        hits25 = s["hit"][0.25]
        hits50 = s["hit"][0.5]
        scores = np.array(s["scores"]) if s["scores"] else np.zeros(1)
        sizes = np.array(s["sizes"])
        print(f"obj {obj:2d}: gt {s['gt']:5d} recall@IoU.25 {hits25 / s['gt'] * 100:5.1f}% "
              f"@IoU.50 {hits50 / s['gt'] * 100:5.1f}% matched {len(s['scores'])} "
              f"median score {np.median(scores):.3f} box px median {np.median(sizes):5.1f} "
              f"p90 {np.percentile(sizes, 90):5.1f}")


if __name__ == "__main__":
    main()
