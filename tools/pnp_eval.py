"""PnP evaluation of the pose model: ADD-S, rotation and translation error on a split."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets" / "gear"
TEETH = 8


def symmetry_rotations():
    return [cv2.Rodrigues(np.array([0., 0., k * 2 * np.pi / TEETH]))[0] for k in range(TEETH)]


def geodesic_degrees(first, second):
    cosine = (np.trace(first @ second.T) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def roi_box(obj, data, split):
    label = data / "pose/labels" / split / (Path(obj["crop_image"]).stem + ".txt")
    values = np.fromstring(label.read_text(encoding="ascii"), sep=" ")
    _, _, width, height = obj["crop_xywh"]
    cx, cy, bw, bh = values[1:5] * [width, height, width, height]
    return np.array([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2])


def iou(first, second):
    x1, y1 = max(first[0], second[0]), max(first[1], second[1])
    x2, y2 = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_first = (first[2] - first[0]) * (first[3] - first[1])
    area_second = (second[2] - second[0]) * (second[3] - second[1])
    return intersection / (area_first + area_second - intersection)


def predict_points(model, image, target_box, imgsz, conf, tta):
    """Return (predicted xy in crop pixels, confidence) for the detection matching the ROI box."""
    scales = [imgsz] if not tta else sorted({int(imgsz * 0.75), imgsz, int(imgsz * 1.25)})
    collected, confidences = [], []
    for scale in scales:
        result = model.predict(image, imgsz=scale, conf=conf, verbose=False, device=0)[0]
        if result.keypoints is None or len(result.keypoints.xy) == 0:
            continue
        boxes = result.boxes.xyxy.cpu().numpy()
        scores = [iou(box, target_box) for box in boxes]
        index = int(np.argmax(scores))
        if scores[index] < 0.5:
            continue
        confidence = result.keypoints.conf[index].cpu().numpy()
        if confidence.max() > 1.0 or confidence.min() < 0.0:
            confidence = 1.0 / (1.0 + np.exp(-confidence))
        collected.append(result.keypoints.xy[index].cpu().numpy())
        confidences.append(confidence)
    if not collected:
        return None, None
    return np.mean(collected, axis=0), np.max(confidences, axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=ROOT / "runs/pose/fit/weights/best.pt")
    parser.add_argument("--data-root", type=Path, default=DATA)
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=40, help="number of scenes")
    parser.add_argument("--imgsz", type=int, default=192)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--gt", action="store_true", help="control: solve PnP from GT keypoints")
    parser.add_argument("--keep", choices=("conf", "gt"), default="conf", help="which predicted points enter PnP")
    parser.add_argument("--min-conf", type=float, default=0.5)
    parser.add_argument("--tta", action="store_true", help="average predictions over three scales")
    args = parser.parse_args()

    data_root = args.data_root
    points = np.asarray(json.loads((data_root / "keypoints_3d.json").read_text(encoding="utf-8"))["points"], dtype=float)
    diameter = float(np.linalg.norm(points.max(0) - points.min(0)))
    model = YOLO(str(args.weights))
    symmetries = symmetry_rotations()

    records = sorted((data_root / "annotations" / args.split).glob("*.json"))[: args.limit]
    add_s, rotation_errors, translation_errors, reprojections = [], [], [], []
    skipped = 0
    for record_path in records:
        record = json.loads(record_path.read_text(encoding="utf-8"))
        K = np.asarray(record["K"], dtype=float)
        for obj in record["objects"]:
            target_box = roi_box(obj, data_root, args.split)
            left, top = obj["crop_xywh"][:2]
            order = np.asarray(obj["yolo_pose_order"]) - 1
            object_points = points[order]
            if args.gt:
                xyv = np.asarray(obj["keypoints_xyv"], dtype=float)
                keep = xyv[:, 2] == 2
                image_points = xyv[:, :2][keep]
                object_points = points[keep]
            else:
                if obj["pose_supervised"] < 4:
                    skipped += 1
                    continue
                image = cv2.imread(str(data_root / obj["crop_image"]), cv2.IMREAD_GRAYSCALE)
                predicted, confidence = predict_points(model, image, target_box, args.imgsz, args.conf, args.tta)
                if predicted is None:
                    skipped += 1
                    continue
                keep = confidence > args.min_conf
                if args.keep == "gt":
                    keep = np.asarray(obj["keypoints_xyv"], dtype=float)[:, 2] == 2
                if keep.sum() < 4:
                    skipped += 1
                    continue
                image_points = (predicted + np.array([left, top], dtype=float))[keep]
                object_points = object_points[keep]
            if len(object_points) < 4:
                skipped += 1
                continue
            ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                object_points, image_points, K, None,
                iterationsCount=300, reprojectionError=3.0, confidence=0.995,
                flags=cv2.SOLVEPNP_EPNP)
            if not ok or inliers is None or len(inliers) < 4:
                skipped += 1
                continue
            rotation_est, _ = cv2.Rodrigues(rvec)
            translation_est = tvec.ravel()
            rotation_gt = np.asarray(obj["R"], dtype=float)
            translation_gt = np.asarray(obj["t_mm"], dtype=float)
            moved_est = points @ rotation_est.T + translation_est
            moved_gt = points @ rotation_gt.T + translation_gt
            distance = np.linalg.norm(moved_est[:, None, :] - moved_gt[None, :, :], axis=2)
            add_s.append(float(distance.min(axis=1).mean()))
            rotation_errors.append(min(geodesic_degrees(rotation_est, rotation_gt @ symmetry)
                                       for symmetry in symmetries))
            translation_errors.append(float(np.linalg.norm(translation_est - translation_gt)))
            projected, _ = cv2.projectPoints(object_points[inliers.ravel()], rvec, tvec, K, None)
            reprojections.append(float(np.linalg.norm(projected.reshape(-1, 2) - image_points[inliers.ravel()], axis=1).mean()))

    add_s = np.array(add_s)
    rotation_errors = np.array(rotation_errors)
    translation_errors = np.array(translation_errors)
    print(f"objects solved: {len(add_s)}, skipped: {skipped}, diameter {diameter:.1f} mm")
    print(f"ADD-S: median {np.median(add_s):.2f} mm, mean {add_s.mean():.2f} mm, p90 {np.percentile(add_s, 90):.2f} mm")
    print(f"ADD-S < 2 mm: {(add_s < 2).mean():.3f}; < 5 mm: {(add_s < 5).mean():.3f}; < 10 mm: {(add_s < 10).mean():.3f}")
    print(f"rotation error: median {np.median(rotation_errors):.2f} deg, mean {rotation_errors.mean():.2f} deg, "
          f"p90 {np.percentile(rotation_errors, 90):.2f} deg")
    print(f"rotation < 2 deg: {(rotation_errors < 2).mean():.3f}; < 5 deg: {(rotation_errors < 5).mean():.3f}; "
          f"< 10 deg: {(rotation_errors < 10).mean():.3f}")
    print(f"translation: median {np.median(translation_errors):.2f} mm, p90 {np.percentile(translation_errors, 90):.2f} mm")
    print(f"PnP reprojection on inliers: median {np.median(reprojections):.2f} px")
    print(f"success (ADD-S < 5 mm and rotation < 5 deg): {((add_s < 5) & (rotation_errors < 5)).mean():.3f}")


if __name__ == "__main__":
    main()

