"""Keypoint error statistics on a split, using GT visibility for the comparison."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=ROOT / "datasets/gear")
    parser.add_argument("--weights", type=Path, default=ROOT / "runs/pose/fit/weights/best.pt")
    parser.add_argument("--split", default="test")
    parser.add_argument("--imgsz", type=int, default=192)
    parser.add_argument("--limit", type=int, default=40)
    args = parser.parse_args()

    model = YOLO(str(args.weights))
    records = sorted((args.data_root / "annotations" / args.split).glob("*.json"))[: args.limit]
    errors, upper, lower, by_visibility = [], [], [], {3: [], 4: [], 5: [], 6: [], 7: [], 8: [], 9: []}
    skipped = 0
    for record_path in records:
        record = json.loads(record_path.read_text(encoding="utf-8"))
        for obj in record["objects"]:
            label = args.data_root / "pose/labels" / args.split / (Path(obj["crop_image"]).stem + ".txt")
            values = np.fromstring(label.read_text(encoding="ascii"), sep=" ")
            left, top, width, height = obj["crop_xywh"]
            cx, cy, bw, bh = values[1:5] * [width, height, width, height]
            target_box = np.array([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2])
            image = cv2.imread(str(args.data_root / obj["crop_image"]), cv2.IMREAD_GRAYSCALE)
            result = model.predict(image, imgsz=args.imgsz, conf=0.25, verbose=False, device=0)[0]
            if result.keypoints is None or len(result.keypoints.xy) == 0:
                skipped += 1
                continue
            boxes = result.boxes.xyxy.cpu().numpy()
            ious = [max(0.0, min(box[2], target_box[2]) - max(box[0], target_box[0])) *
                    max(0.0, min(box[3], target_box[3]) - max(box[1], target_box[1])) /
                    (((box[2] - box[0]) * (box[3] - box[1])) + ((target_box[2] - target_box[0]) * (target_box[3] - target_box[1])) -
                     max(0.0, min(box[2], target_box[2]) - max(box[0], target_box[0])) *
                     max(0.0, min(box[3], target_box[3]) - max(box[1], target_box[1])))
                    for box in boxes]
            index = int(np.argmax(ious))
            if ious[index] < 0.5:
                skipped += 1
                continue
            predicted = result.keypoints.xy[index].cpu().numpy()
            visible = values[5:].reshape(16, 3)[:, 2] == 2
            if visible.sum() < 3:
                skipped += 1
                continue
            target = (values[5:].reshape(16, 3)[:, :2] * [width, height])
            distance = np.linalg.norm(predicted - target, axis=1)
            errors.extend(distance[visible].tolist())
            upper.extend(distance[:8][visible[:8]].tolist())
            lower.extend(distance[8:][visible[8:]].tolist())
            bucket = min(9, max(3, int(visible.sum())))
            by_visibility[bucket].extend(distance[visible].tolist())

    errors = np.array(errors)
    print(f"objects: {len(errors)} points, skipped {skipped}")
    print(f"mean {errors.mean():.2f} px | median {np.median(errors):.2f} | p90 {np.percentile(errors, 90):.2f} | "
          f"max {errors.max():.1f}")
    for threshold in (1, 2, 3, 5, 10):
        print(f"PCK@{threshold}px {(errors <= threshold).mean():.3f}", end="; ")
    print()
    print(f"upper ring: mean {np.mean(upper):.2f} px, median {np.median(upper):.2f}, >10px {(np.array(upper) > 10).mean():.3f}")
    print(f"lower ring: mean {np.mean(lower):.2f} px, median {np.median(lower):.2f}, >10px {(np.array(lower) > 10).mean():.3f}")
    for bucket, values in by_visibility.items():
        if values:
            values = np.array(values)
            print(f"visible {bucket}: points {len(values)}, mean {values.mean():.2f} px, >10px {(values > 10).mean():.3f}")


if __name__ == "__main__":
    main()

