"""Fix obj_000017 keypoint labels: the KP5 metadata declares symmetry order 18, but the keypoint set
is only invariant under 60-degree rotations (order 6). The stored 2D keypoints were projected with
R @ Rz(2*pi*phase/18), which for 2/3 of instances rotates the labelled points to non-feature positions.

The physical pose R is stored in the annotations, so the labels are recomputed exactly with order 6.
Visibility status is set to 2 for points inside the image (Ultralytics uses every point with v > 0;
occluded points were already supervised as v=1).

Run from the repository root:
    python tools/fix_bushing_labels.py --scenes work/datasets/xyzibd_kp5 --keypoints <metadata keypoints.json>
"""
import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def rot_z(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenes", type=Path, default=ROOT / "work/datasets/xyzibd_kp5")
    ap.add_argument("--keypoints", type=Path, required=True)
    ap.add_argument("--part", type=int, default=17)
    ap.add_argument("--order", type=int, default=6)
    a = ap.parse_args()
    spec = json.loads(a.keypoints.read_text(encoding="utf-8"))
    points = np.array([p["xyz"] for p in spec["objects"][str(a.part)]["points"]], float)
    current = json.loads((a.scenes / "keypoints.json").read_text(encoding="utf-8"))
    backup = a.scenes / "keypoints_original.json"
    if not backup.exists():
        shutil.copy2(a.scenes / "keypoints.json", backup)
    current["objects"][str(a.part)]["label_symmetry"]["order"] = a.order
    (a.scenes / "keypoints.json").write_text(json.dumps(current, ensure_ascii=False, indent=1), encoding="utf-8")
    changed = total = 0
    for split in ("train", "val", "test"):
        for path in sorted((a.scenes / "annotations" / split).glob("*.json")):
            rec = json.loads(path.read_text(encoding="utf-8"))
            K = np.asarray(rec["K"], float)
            width, height = rec["width"], rec["height"]
            touched = False
            for obj in rec["objects"]:
                if obj["obj_id"] != a.part:
                    continue
                total += 1
                R = np.asarray(obj["R"], float)
                t = np.asarray(obj["t_mm"], float)
                phase = max(range(a.order), key=lambda k: np.trace(R @ rot_z(2 * math.pi * k / a.order)))
                R_label = R @ rot_z(2 * math.pi * phase / a.order)
                camera = points @ R_label.T + t
                uv = (camera @ K.T)
                uv = uv[:, :2] / uv[:, 2:]
                status = np.where((camera[:, 2] > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < width)
                                  & (uv[:, 1] >= 0) & (uv[:, 1] < height), 2, 0)
                new = np.column_stack((uv, status)).round(3).tolist()
                if obj.get("label_phase") != phase or obj.get("keypoints_xyv") != new:
                    changed += 1
                obj["keypoints_xyv"] = new
                obj["label_phase"] = phase
                touched = True
            if touched:
                path.write_text(json.dumps(rec, separators=(",", ":")), encoding="utf-8")
        print(split, "done", flush=True)
    print(f"part {a.part}: order {a.order}, instances {total}, changed {changed}")


if __name__ == "__main__":
    main()
