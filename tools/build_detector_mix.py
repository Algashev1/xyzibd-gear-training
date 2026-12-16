"""Build a mixed synthetic+real detection dataset: Parts v2 train/val plus real frames of the 10 non-target scenes.

Real frames come from the official XYZ-IBD val scenes 000015..000070 (which contain no target-class frames
of scenes 000000/5/10/20/40, so the KP5 target scenes stay fully held out). Images and labels are hard-linked
to avoid copying.
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYN = ROOT / "work/datasets/xyzibd_parts_v2/detect"
REAL = ROOT / "work/xyzibd_val/val"
OUT = ROOT / "work/datasets/parts_real_mix"
NAMES = ["obj_000001", "obj_000002", "obj_000004", "obj_000005", "obj_000006", "obj_000008", "obj_000009",
         "obj_000010", "obj_000011", "obj_000012", "obj_000013", "obj_000014", "obj_000015", "obj_000016",
         "obj_000017"]
CLASS = {name: i for i, name in enumerate(NAMES)}
TARGET = {"000000", "000005", "000010", "000020", "000040"}


def link(src, dst):
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        import shutil
        shutil.copy2(src, dst)


def real_label(scene_dir: Path, frame: str) -> str:
    gt = json.loads((scene_dir / "scene_gt_xyz.json").read_text())
    info = json.loads((scene_dir / "scene_gt_info_xyz.json").read_text())
    rows = []
    for obj, meta in zip(gt[frame], info[frame], strict=True):
        if meta["visib_fract"] < 0.1:
            continue
        x, y, w, h = meta["bbox_visib"]
        if w < 4 or h < 4:
            continue
        class_id = CLASS[f"obj_{obj['obj_id']:06d}"]
        rows.append(f"{class_id} {(x + w / 2) / 1440:.7g} {(y + h / 2) / 1080:.7g} "
                    f"{w / 1440:.7g} {h / 1080:.7g}")
    return "\n".join(rows) + ("\n" if rows else "")


def main():
    for split in ("train", "val"):
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
    # synthetic parts v2
    for split in ("train", "val"):
        for img in sorted((SYN / "images" / split).glob("*.jpg")):
            name = f"syn_{img.name}"
            link(img, OUT / "images" / split / name)
            label = SYN / "labels" / split / f"{img.stem}.txt"
            if label.is_file():
                link(label, OUT / "labels" / split / f"syn_{img.stem}.txt")
    # real non-target scenes: 40 frames train, 10 val
    for scene_dir in sorted(REAL.iterdir()):
        if not (scene_dir / "scene_gt_xyz.json").is_file() or scene_dir.name in TARGET:
            continue
        frames = sorted((scene_dir / "gray_xyz").glob("*.png"))
        for index, img in enumerate(frames):
            split = "train" if index < 40 else "val"
            name = f"real_{scene_dir.name}_{img.stem}.png"
            link(img, OUT / "images" / split / name)
            text = real_label(scene_dir, str(int(img.stem)))
            (OUT / "labels" / split / f"real_{scene_dir.name}_{img.stem}.txt").write_text(text, encoding="ascii")
        print(scene_dir.name, "done", flush=True)
    (OUT / "data.yaml").write_text(
        f"path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\n"
        "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)), encoding="utf-8")
    print("images", len(list((OUT / 'images/train').iterdir())), len(list((OUT / 'images/val').iterdir())))


if __name__ == "__main__":
    main()
