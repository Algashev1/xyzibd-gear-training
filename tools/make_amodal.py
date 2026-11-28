"""Build an amodal pose dataset: occluded-but-in-frame points get label v=1 with real coordinates."""
import json
import os
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--src", type=Path, default=ROOT / "datasets" / "gear_hr")
parser.add_argument("--dst", type=Path, default=ROOT / "datasets" / "gear_hr_amodal")
_arguments = parser.parse_args()
SRC = _arguments.src
DST = _arguments.dst
SPLITS = ("train", "val", "test")


def main():
    if DST.exists():
        shutil.rmtree(DST)
    counts = {"v0": 0, "v1": 0, "v2": 0}
    objects = 0
    for split in SPLITS:
        for kind in ("images", "labels"):
            (DST / "pose" / kind / split).mkdir(parents=True, exist_ok=True)
        for path in (SRC / "pose" / "images" / split).glob("*.jpg"):
            os.link(path, DST / "pose" / "images" / split / path.name)
        for record_path in (SRC / "annotations" / split).glob("*.json"):
            record = json.loads(record_path.read_text(encoding="utf-8"))
            for obj in record["objects"]:
                stem = Path(obj["crop_image"]).stem
                values = np.fromstring((SRC / "pose/labels" / split / f"{stem}.txt").read_text(encoding="ascii"), sep=" ")
                left, top, width, height = obj["crop_xywh"]
                xyv = np.asarray(obj["keypoints_xyv"], dtype=float)
                order = np.asarray(obj["yolo_pose_order"]) - 1
                selected = xyv[order]
                normalized = (selected[:, :2] - [left, top]) / [width, height]
                inside = ((normalized >= 0) & (normalized < 1)).all(axis=1)
                status = selected[:, 2]
                label = np.zeros((16, 3))
                visible = (status == 2) & inside
                occluded = (status == 1) & inside
                label[visible, :2] = normalized[visible]
                label[visible, 2] = 2
                label[occluded, :2] = normalized[occluded]
                label[occluded, 2] = 1
                counts["v0"] += int((label[:, 2] == 0).sum())
                counts["v1"] += int(occluded.sum())
                counts["v2"] += int(visible.sum())
                objects += 1
                row = "0 " + " ".join(f"{float(value):.7g}" for value in values[1:5])
                row += " " + " ".join(f"{float(value):.7g}" for value in label.ravel())
                (DST / "pose" / "labels" / split / f"{stem}.txt").write_text(row + "\n", encoding="ascii")
        print(f"{split}: images and labels written", flush=True)

    shutil.copy2(SRC / "pose" / "data.yaml", DST / "pose" / "data.yaml")
    for name in ("keypoints_3d.json", "generation.json", "summary.json", "appearance.json"):
        if (SRC / name).exists():
            shutil.copy2(SRC / name, DST / name)
    print(f"objects {objects}; labels v0 {counts['v0']}, v1 {counts['v1']}, v2 {counts['v2']}")
    print(f"mean supervised points: {(counts['v1'] + counts['v2']) / objects:.2f}")


if __name__ == "__main__":
    main()


