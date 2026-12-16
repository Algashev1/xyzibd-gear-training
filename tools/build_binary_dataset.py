"""Build a binary (one class) detection dataset for a KP5 part.

Positives: synthetic Parts v2 frames that contain the part, labels rewritten to class 0.
Negatives: real frames of the 10 non-target val scenes (empty labels) and synthetic frames of
Parts v2 that do not contain the part. Real target scenes are never used.
"""
import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYN = ROOT / "work/datasets/xyzibd_parts_v2/detect"
REAL = ROOT / "work/xyzibd_val/val"
NAMES = ["obj_000001", "obj_000002", "obj_000004", "obj_000005", "obj_000006", "obj_000008", "obj_000009",
         "obj_000010", "obj_000011", "obj_000012", "obj_000013", "obj_000014", "obj_000015", "obj_000016",
         "obj_000017"]
TARGET = {"000000", "000005", "000010", "000020", "000040"}


def link(src, dst):
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        import shutil
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, required=True)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    out = a.out or ROOT / f"work/datasets/binary_{a.part:06d}"
    target = NAMES.index(f"obj_{a.part:06d}")  # class index in the 15-class list
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        positive = 0
        for img in sorted((SYN / "images" / split).glob("*.jpg")):
            label_path = SYN / "labels" / split / f"{img.stem}.txt"
            lines = label_path.read_text().splitlines() if label_path.is_file() else []
            hits = []
            for line in lines:
                parts = line.split()
                if int(parts[0]) == target:
                    hits.append("0 " + " ".join(parts[1:]))
            if not hits:
                continue
            positive += 1
            link(img, out / "images" / split / f"pos_{img.name}")
            (out / "labels" / split / f"pos_{img.stem}.txt").write_text("\n".join(hits) + "\n", encoding="ascii")
        negative = 0
        # synthetic frames without the part, subsampled to keep the dataset balanced
        for index, img in enumerate(sorted((SYN / "images" / split).glob("*.jpg"))):
            label_path = SYN / "labels" / split / f"{img.stem}.txt"
            lines = label_path.read_text().splitlines() if label_path.is_file() else []
            if any(int(line.split()[0]) == target for line in lines):
                continue
            if index % 4:
                continue
            negative += 1
            link(img, out / "images" / split / f"neg_{img.name}")
            (out / "labels" / split / f"neg_{img.stem}.txt").write_text("", encoding="ascii")
        if split == "train":
            for scene_dir in sorted(REAL.iterdir()):
                if not (scene_dir / "scene_gt_xyz.json").is_file() or scene_dir.name in TARGET:
                    continue
                for index, img in enumerate(sorted((scene_dir / "gray_xyz").glob("*.png"))):
                    if index >= 40:
                        continue
                    negative += 1
                    name = f"neg_real_{scene_dir.name}_{img.stem}.png"
                    link(img, out / "images" / split / name)
                    (out / "labels" / split / f"neg_real_{scene_dir.name}_{img.stem}.txt").write_text("", encoding="ascii")
        print(split, "positive", positive, "negative", negative, flush=True)
    (out / "data.yaml").write_text(
        f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: obj_{a.part:06d}\n",
        encoding="utf-8")


if __name__ == "__main__":
    main()
