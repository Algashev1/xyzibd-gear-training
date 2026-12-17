"""Recompute the 2D keypoints of selected KP5 parts from a new keypoint registry.

The physical pose R is stored in each annotation, so any new 3D keypoint set can be projected
without re-rendering. The label phase follows label_symmetry of the new set (cyclic shift chosen
to maximize trace(R @ Rz) for the part's point-set symmetry).
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def rot_z(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=Path, default=ROOT / "work/datasets/xyzibd_kp5")
    ap.add_argument("--keypoints", type=Path, required=True)
    ap.add_argument("--parts", type=int, nargs="+", required=True)
    a = ap.parse_args()
    registry = json.loads(a.keypoints.read_text(encoding="utf-8"))
    (a.scenes / "keypoints.json").write_text(json.dumps(registry, ensure_ascii=False, indent=1), encoding="utf-8")
    for part in a.parts:
        spec = registry["objects"][str(part)]
        points = np.array([p["xyz"] for p in spec["points"]], float)
        order = int((spec.get("label_symmetry") or {}).get("order", 1))
        changed = total = 0
        for split in ("train", "val", "test"):
            for path in sorted((a.scenes / "annotations" / split).glob("*.json")):
                rec = json.loads(path.read_text(encoding="utf-8"))
                K = np.asarray(rec["K"], float)
                width, height = rec["width"], rec["height"]
                touched = False
                for obj in rec["objects"]:
                    if obj["obj_id"] != part:
                        continue
                    total += 1
                    R = np.asarray(obj["R"], float)
                    t = np.asarray(obj["t_mm"], float)
                    phase = max(range(order), key=lambda k: np.trace(R @ rot_z(2 * math.pi * k / order)))
                    R_label = R @ rot_z(2 * math.pi * phase / order)
                    camera = points @ R_label.T + t
                    uv = camera @ K.T
                    uv = uv[:, :2] / uv[:, 2:]
                    status = np.where((camera[:, 2] > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < width)
                                      & (uv[:, 1] >= 0) & (uv[:, 1] < height), 2, 0)
                    obj["keypoints_xyv"] = np.column_stack((uv, status)).round(3).tolist()
                    obj["label_phase"] = int(phase)
                    changed += 1
                    touched = True
                if touched:
                    path.write_text(json.dumps(rec, separators=(",", ":")), encoding="utf-8")
            print(split, "done", flush=True)
        print(f"obj_{part:06d}: {len(points)} points, order {order}, instances {total}, changed {changed}")


if __name__ == "__main__":
    main()
