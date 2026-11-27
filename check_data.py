"""Verify the frame, crop, and YOLO label files produced by the generator."""
import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from gear_training.assets import ROOT

SPLITS = ("train", "val", "test")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(value, detail):
    if not bool(value):
        raise ValueError(detail)


def check_image(path, size):
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    require(image is not None and image.shape == size, f"Image shape mismatch in {path}")


def same_values(actual, expected, tolerance, detail):
    require(np.allclose(actual, expected, rtol=0., atol=tolerance), detail)


def pixel_box(values, width, height):
    cx, cy, w, h = values * [width, height, width, height]
    return [cx - w / 2, cy - h / 2, w, h]


def check_frame(root, annotation, split, points, names, decode):
    data = read(annotation)
    width, height = data["width"], data["height"]
    stem = annotation.stem
    frame = root / "detect/images" / split / f"{stem}.jpg"
    require(data["image"] == frame.relative_to(root).as_posix(), f"Image path mismatch: {stem}")
    names["detect"].add(stem)
    if decode:
        check_image(frame, (height, width))
    det = (root / "detect/labels" / split / f"{stem}.txt").read_text(encoding="ascii").splitlines()
    require(len(det) == len(data["objects"]), f"Bounding-box count mismatch: {stem}")
    K = np.asarray(data["K"])
    counts = Counter(frames=1, roi=len(det), boxes=len(det), visible=0, occluded=0, outside=0, roi_six=0)
    for row, item in zip(det, data["objects"], strict=True):
        key = f"{stem}/{item['instance']}"
        values = np.fromstring(row, sep=" ")
        require(values.shape == (5,) and values[0] == 0, f"Invalid detection label: {key}")
        x, y, w, h = item["bbox_xywh"]
        same_values(pixel_box(values[1:], width, height), [x, y, w, h], .001, f"Detection box mismatch: {key}")
        require(0 <= x < x + w <= width and 0 <= y < y + h <= height, f"Detection box outside frame: {key}")
        R = np.asarray(item["R"])
        same_values(R @ R.T, np.eye(3), 1e-9, f"Invalid pose matrix: {key}")
        reference = (points @ R.T + np.asarray(item["t_mm"])) @ K.T
        xyv = np.asarray(item["keypoints_xyv"])
        require(xyv.shape == (16, 3), f"Invalid point array: {key}")
        same_values(reference[:, :2] / reference[:, 2:], xyv[:, :2], 1e-5, f"Projection mismatch: {key}")
        flags = xyv[:, 2]
        require(np.isin(flags, [0, 1, 2]).all(), f"Invalid visibility: {key}")
        inside_frame = ((xyv[:, :2] >= 0) & (xyv[:, :2] < [width, height])).all(axis=1)
        frame_edge = (np.minimum(abs(xyv[:, :2]), abs(xyv[:, :2] - [width, height])) < 1e-5).any(axis=1)
        require(((inside_frame == (flags > 0)) | frame_edge).all(), f"Frame visibility mismatch: {key}")
        crop = Path(item["crop_image"])
        require(crop.parent.as_posix() == f"pose/images/{split}", f"Invalid crop split: {key}")
        require(crop.stem not in names["pose"], f"Duplicate crop: {key}")
        names["pose"].add(crop.stem)
        left, top, rw, rh = item["crop_xywh"]
        if decode:
            check_image(root / crop, (rh, rw))
        label = root / "pose/labels" / split / (crop.stem + ".txt")
        values = np.fromstring(label.read_text(encoding="ascii"), sep=" ")
        require(values.shape == (53,) and values[0] == 0, f"Invalid pose label: {key}")
        same_values(pixel_box(values[1:5], rw, rh), [x - left, y - top, w, h], .001, f"Pose box mismatch: {key}")
        order = np.asarray(item["yolo_pose_order"]) - 1
        require(np.array_equal(np.sort(order), np.arange(16)), f"Invalid point ordering: {key}")
        pose = values[5:].reshape(16, 3)
        require((pose >= 0).all() and (pose[:, :2] <= 1.).all() and np.isin(pose[:, 2], [0, 2]).all(), f"Invalid pose values: {key}")
        supervised = pose[:, 2] == 2
        target = (xyv[order, :2] - [left, top]) / [rw, rh]
        expected = (flags[order] == 2) & ((target >= 0) & (target < 1)).all(axis=1)
        edge = (np.minimum(abs(target), abs(target - 1)) < 1e-6).any(axis=1)
        require(((expected == supervised) | edge).all(), f"Pose visibility mismatch: {key}")
        require((pose[~supervised, :2] == 0.).all(), f"Hidden coordinates must be zeroed: {key}")
        same_values(pose[supervised, :2], target[supervised], 7e-7, f"ROI projection mismatch: {key}")
        require(supervised.sum() == item["pose_supervised"], f"Supervised point count mismatch: {key}")
        counts.update(visible=int((flags == 2).sum()), occluded=int((flags == 1).sum()),
                      outside=int((flags == 0).sum()), roi_six=int(supervised.sum() >= 6))
    require(dict(counts) == data["stats"], f"Scene counts mismatch: {stem}")
    return counts


def check_data(root, decode_all=False):
    settings = read(root / "generation.json")
    summary = read(root / "summary.json")
    points = np.asarray(read(root / "keypoints_3d.json")["points"])
    scene_names = set()
    for task in ("detect", "pose"):
        config = yaml.safe_load((root / task / "data.yaml").read_text(encoding="utf-8"))
        require(task != "pose" or config.get("kpt_shape") == [16, 3], "Invalid pose YAML")
        require(all(config.get(split) == f"images/{split}" for split in SPLITS), f"Invalid split paths in {task}/data.yaml")
    for split in SPLITS:
        annotations = sorted((root / "annotations" / split).glob("*.json"))
        require(annotations, f"No annotations in {split}")
        filenames = {path.stem for path in annotations}
        require(scene_names.isdisjoint(filenames), f"Scenes reused in {split}")
        scene_names.update(filenames)
        names = {"detect": set(), "pose": set()}
        counts = Counter()
        for i, annotation in enumerate(annotations):
            counts.update(check_frame(root, annotation, split, points, names,
                                      decode_all or i in (0, len(annotations) // 2, len(annotations) - 1)))
        for task in names:
            for kind, suffix in (("images", "jpg"), ("labels", "txt")):
                directory = root / task / kind / split
                stems = {path.stem for path in directory.glob(f"*.{suffix}")}
                require(stems == names[task], f"Unexpected or missing files in {directory}")
        require(dict(counts) == summary[split], f"Summary mismatch in {split}")
        print(f"{split}: {counts['frames']} scenes, {counts['roi']} ROI, {counts['visible']} visible keypoints", flush=True)
    require(len(scene_names) == settings["scenes"], "Incorrect number of scenes in the dataset")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "datasets/gear")
    parser.add_argument("--decode-all", action="store_true", help="Decode every JPEG instead of sampling scenes")
    args = parser.parse_args()
    try:
        check_data(args.dataset.resolve(), args.decode_all)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
