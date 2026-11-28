"""Validate the structure and labels of the xyzibd_gear_v2 dataset."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

SPLITS = ("train", "val", "test")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path,
                        default=Path(r"C:\Users\Algashev\Documents\GitHub\xyzibd-gear-training\datasets_v2\xyzibd_gear_v2"))
    parser.add_argument("--scenes", type=int, default=40, help="scenes checked per split (0 = all)")
    args = parser.parse_args()
    root = args.data_root

    for task in ("detect", "pose"):
        configuration = yaml.safe_load((root / task / "data.yaml").read_text(encoding="utf-8"))
        print(f"{task}/data.yaml: {configuration}")
        if task == "pose" and configuration.get("kpt_shape") != [16, 3]:
            raise SystemExit("pose data.yaml must declare kpt_shape [16, 3]")

    summary = json.loads((root / "summary.json").read_text(encoding="utf-8")) if (root / "summary.json").exists() else None
    totals = {}
    for split in SPLITS:
        detect_images = sorted((root / "detect/images" / split).glob("*.jpg"))
        detect_labels = sorted((root / "detect/labels" / split).glob("*.txt"))
        pose_images = sorted((root / "pose/images" / split).glob("*.jpg"))
        pose_labels = sorted((root / "pose/labels" / split).glob("*.txt"))
        annotations = sorted((root / "annotations" / split).glob("*.json"))
        print(f"{split}: detect {len(detect_images)}/{len(detect_labels)}, pose {len(pose_images)}/{len(pose_labels)}, "
              f"annotations {len(annotations)}")
        if not (len(detect_images) == len(detect_labels) == len(annotations)):
            raise SystemExit(f"frame count mismatch in {split}")
        if len(pose_images) != len(pose_labels):
            raise SystemExit(f"crop count mismatch in {split}")

        frames = annotations if args.scenes == 0 else annotations[: args.scenes]
        counts = Counter(frames=0, boxes=0, roi=0, visible=0, occluded=0, empty_frames=0)
        flag_counter = Counter()
        for annotation_path in frames:
            record = json.loads(annotation_path.read_text(encoding="utf-8"))
            stem = annotation_path.stem
            detect_rows = (root / "detect/labels" / split / f"{stem}.txt").read_text(encoding="ascii").splitlines()
            detect_rows = [row for row in detect_rows if row.strip()]
            counts["frames"] += 1
            counts["boxes"] += len(detect_rows)
            if not detect_rows:
                counts["empty_frames"] += 1
            if len(detect_rows) != len(record.get("objects", [])):
                raise SystemExit(f"{split}/{stem}: detect rows {len(detect_rows)} != objects {len(record.get('objects', []))}")
            for row, obj in zip(detect_rows, record["objects"], strict=True):
                values = np.fromstring(row, sep=" ")
                if values.shape != (5,) or values[0] != 0:
                    raise SystemExit(f"{split}/{stem}: bad detect row {row!r}")
                if not np.all((values[1:] >= 0) & (values[1:] <= 1)):
                    raise SystemExit(f"{split}/{stem}: detect box out of range")
                crop = root / obj["crop_image"]
                if not crop.is_file():
                    raise SystemExit(f"missing crop {crop}")
                label_path = root / "pose/labels" / split / (crop.stem + ".txt")
                pose = np.fromstring(label_path.read_text(encoding="ascii"), sep=" ")
                if pose.shape != (53,) or pose[0] != 0:
                    raise SystemExit(f"{split}/{crop.stem}: bad pose label shape {pose.shape}")
                keypoints = pose[5:].reshape(16, 3)
                flags = keypoints[:, 2].astype(int)
                if not np.isin(flags, [0, 1, 2]).all():
                    raise SystemExit(f"{split}/{crop.stem}: bad visibility flags")
                if not np.all((keypoints[flags > 0, :2] >= 0) & (keypoints[flags > 0, :2] <= 1)):
                    raise SystemExit(f"{split}/{crop.stem}: keypoint out of range")
                if np.any(keypoints[flags == 0, :2] != 0):
                    raise SystemExit(f"{split}/{crop.stem}: hidden points must be zeroed")
                flag_counter.update(flags.tolist())
                counts["roi"] += 1
                counts["visible"] += int((flags == 2).sum())
                counts["occluded"] += int((flags == 1).sum())
                xyv = np.asarray(obj["keypoints_xyv"], dtype=float)
                if xyv.shape != (16, 3):
                    raise SystemExit(f"{split}/{crop.stem}: keypoints_xyv shape {xyv.shape}")
        totals[split] = (dict(counts), dict(flag_counter))
        print(f"  checked {counts['frames']} frames, boxes {counts['boxes']}, crops {counts['roi']}, "
              f"empty frames {counts['empty_frames']}, flags {dict(flag_counter)}")
        if summary:
            expected = summary["splits"][split]
            print(f"  summary.json: frames {expected['frames']}, roi {expected['roi']}, visible {expected['visible']}")
            if args.scenes == 0 and (counts["frames"] != expected["frames"] or counts["roi"] != expected["roi"]):
                raise SystemExit(f"{split}: counts differ from summary.json")
    print("validation passed")


if __name__ == "__main__":
    main()
