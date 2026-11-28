"""Run both trained modules on hi-res test scenes and draw the result."""
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets" / "gear_hr"
OUT = ROOT / "runs" / "demo"
OUT.mkdir(parents=True, exist_ok=True)

detector = YOLO(str(ROOT / "runs/detect/fit/weights/best.pt"))
poser = YOLO(str(ROOT / "runs_hr_amodal/pose/s_amodal/weights/best.pt"))

frames = sorted((DATA / "detect/images/test").glob("*.jpg"))
count = int(sys.argv[1]) if len(sys.argv) > 1 else 2
for frame_path in frames[:count]:
    image = cv2.imread(str(frame_path), cv2.IMREAD_GRAYSCALE)
    canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    detection = detector.predict(image, imgsz=1024, conf=0.35, verbose=False, device=0)[0]
    boxes = detection.boxes.xyxy.cpu().numpy()
    for index, (x1, y1, x2, y2) in enumerate(boxes):
        cv2.rectangle(canvas, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 1)
        width, height = x2 - x1, y2 - y1
        pad_x, pad_y = 0.08 * width, 0.08 * height
        left = int(max(0, x1 - pad_x))
        top = int(max(0, y1 - pad_y))
        right = int(min(image.shape[1], x2 + pad_x))
        bottom = int(min(image.shape[0], y2 + pad_y))
        crop = image[top:bottom, left:right]
        if crop.size == 0:
            continue
        pose = poser.predict(crop, imgsz=256, conf=0.35, verbose=False, device=0)[0]
        if pose.keypoints is None or len(pose.keypoints.xy) == 0:
            continue
        best = int(pose.boxes.conf.argmax())
        points = pose.keypoints.xy[best].cpu().numpy()
        confidence = pose.keypoints.conf[best].cpu().numpy()
        if confidence.max() > 1.0 or confidence.min() < 0.0:
            confidence = 1.0 / (1.0 + np.exp(-confidence))
        for point_index, (px, py) in enumerate(points + np.array([left, top])):
            if confidence[point_index] < 0.5:
                continue
            colour = (0, 0, 255) if point_index < 8 else (255, 0, 0)
            cv2.circle(canvas, (int(round(px)), int(round(py))), 3, colour, -1)
    target = OUT / f"{frame_path.stem}_amodal.png"
    cv2.imwrite(str(target), canvas)
    print(frame_path.name, len(boxes), "boxes ->", target)

