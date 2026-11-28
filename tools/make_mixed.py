"""Merge the 720p and 1440p amodal datasets into one scale-mixed dataset."""
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DST = ROOT / "datasets" / "gear_mixed_amodal"
SOURCES = (("lo", ROOT / "datasets" / "gear_amodal"), ("hi", ROOT / "datasets" / "gear_hr_amodal"))
SPLITS = ("train", "val", "test")


def main():
    if DST.exists():
        shutil.rmtree(DST)
    totals = {}
    for split in SPLITS:
        for kind in ("images", "labels"):
            (DST / "pose" / kind / split).mkdir(parents=True, exist_ok=True)
        count = 0
        for prefix, source in SOURCES:
            for image in (source / "pose" / "images" / split).glob("*.jpg"):
                os.link(image, DST / "pose" / "images" / split / f"{prefix}_{image.name}")
                shutil.copy2(source / "pose" / "labels" / split / (image.stem + ".txt"),
                             DST / "pose" / "labels" / split / f"{prefix}_{image.stem}.txt")
                count += 1
        totals[split] = count
        print(f"{split}: {count} images", flush=True)
    shutil.copy2(SOURCES[1][1] / "pose" / "data.yaml", DST / "pose" / "data.yaml")
    for name in ("keypoints_3d.json", "generation.json", "summary.json", "appearance.json"):
        if (SOURCES[1][1] / name).exists():
            shutil.copy2(SOURCES[1][1] / name, DST / name)
    print(totals)


if __name__ == "__main__":
    main()

