"""Build a YOLO-seg dataset for the bushing from the existing KP5 crops and rendered scene masks."""
import argparse
import csv
import json
import os
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def polygons(mask, cw, ch, min_area=8, eps=1.0):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lines = []
    for contour in contours:
        if cv2.contourArea(contour) < min_area:
            continue
        approx = cv2.approxPolyDP(contour, eps, True).reshape(-1, 2)
        if len(approx) < 3:
            continue
        pts = approx.astype(float) / [cw, ch]
        lines.append("0 " + " ".join(f"{x:.5f} {y:.5f}" for x, y in pts))
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", type=Path, default=ROOT / "work/crops/kp5_v5/obj_000017")
    ap.add_argument("--masks", type=Path, default=ROOT / "work/kp5_masks/obj_000017")
    ap.add_argument("--out", type=Path, default=ROOT / "work/seg_bushing")
    ap.add_argument("--variants", nargs="+", default=["v0", "v1"])
    a = ap.parse_args()
    for split in ("train", "val"):
        for sub in ("images", "labels"):
            (a.out / sub / split).mkdir(parents=True, exist_ok=True)
        rows = {}
        with open(a.crops / "depth" / f"{split}.csv", encoding="ascii") as f:
            reader = csv.DictReader(f)
            count = 0
            last_scene = None
            scene_mask = None
            for row in reader:
                name = row["name"]
                parts = name.split("_")
                if parts[-1] not in a.variants:
                    continue
                scene = parts[0] + "_" + parts[1]
                instance = int(parts[2])
                if scene != last_scene:
                    mask_path = a.masks / split / f"{scene}.png"
                    scene_mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED) if mask_path.is_file() else None
                    last_scene = scene
                if scene_mask is None:
                    continue
                x, y, w, h = (int(row[k]) for k in ("crop_x", "crop_y", "crop_w", "crop_h"))
                local = (scene_mask[y:y + h, x:x + w] == instance + 1)
                if local.shape != (h, w) or local.sum() < 8:
                    continue
                lines = polygons(local, w, h)
                if not lines:
                    continue
                dst_img = a.out / "images" / split / f"{name}.jpg"
                if not dst_img.exists():
                    src = a.crops / "images" / split / f"{name}.jpg"
                    if not src.is_file():
                        continue
                    os.link(src, dst_img)
                (a.out / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="ascii")
                count += 1
                if count % 20000 == 0:
                    print(split, count, flush=True)
        print(split, "done", count, flush=True)
    (a.out / "data.yaml").write_text(
        f"path: {a.out.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: obj_000017\n",
        encoding="utf-8")


if __name__ == "__main__":
    main()
