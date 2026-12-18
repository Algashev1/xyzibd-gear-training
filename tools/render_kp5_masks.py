"""Render instance masks for the bushing (obj_000017) from the KP5 annotations.

The released KP5 scenes are regenerated deterministically (same seed/profile/geometry as the release;
the annotations match exactly). For every scene containing obj_000017 we save a uint16 mask where
pixels of bushing instance `instance` have value `instance + 1` (all other pixels 0).
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / ".tmp/assets/xyzibd-kp5-v1__xyzibd-kp5-v1-code/tools"
sys.path.insert(0, str(CODE))
import xyzibd_dataset_kp5 as kg  # noqa: E402
import xyzibd_dataset_parts_v2 as pv2  # noqa: E402


def mask_for(index, split, out, parts, width, height, seed, base_profile, part=17):
    name = f"kp5_{index:06d}"
    rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
    profile = pv2.varied(base_profile, rng)
    family = kg.SCHEDULE[index % len(kg.SCHEDULE)]
    empty = index % 50 == 49
    kind, classes = kg.composition(index, rng)
    entries, K, angle, shift, tray = pv2.build_scene(rng, parts, classes, family, width, height)
    if empty:
        entries, kind, classes = [], "empty", []
    background = pv2.backdrop(rng, (width, height), K, angle, shift, tray,
                              walls=family == "heap" or rng.random() < .3)
    centre = np.asarray([width / 2, height / 2]); zoom = profile.zoom
    K = K.copy(); K[:2, :] *= zoom; K[:2, 2] += (1 - zoom) * centre
    transform = np.column_stack((np.eye(2) * zoom, (1 - zoom) * centre))
    surround = background.astype(np.float32)
    warped = cv2.warpAffine(surround, transform, (width, height), borderMode=cv2.BORDER_CONSTANT, borderValue=-1.)
    background = np.where(warped < 0, cv2.GaussianBlur(surround, (0, 0), 23), warped)
    background = np.clip((background * .94 + 6) * profile.background_gain * rng.uniform(.4, 1.05), 0, 255).astype(np.uint8)
    if empty:
        for _ in range(int(rng.integers(14, 38))):
            x, y = (int(z) for z in rng.uniform([.08 * width, .1 * height], [.92 * width, .9 * height]))
            a, b = (int(z) for z in rng.uniform([21, 12], [87, 68]))
            ang = float(rng.uniform(0, 180)); c = int(rng.integers(51, 178))
            cv2.ellipse(background, (x, y), (a, b), ang, 0, 360, c, -1, cv2.LINE_AA)
            cv2.ellipse(background, (x, y), (a, b), ang, 180, 350, min(255, c + 60), 4, cv2.LINE_AA)
    scene = pv2.shade(parts, entries, K, profile, rng, width, height)
    image, inst, amodal, depths = kg.draw(scene, parts, background)
    mask = np.zeros(inst.shape, np.uint16)
    found = False
    for idx, (obj, *_rest) in enumerate(scene):
        if obj == part:
            mask[inst == idx] = idx + 1
            found = True
    if not found or not mask.any():
        return None
    path = out / split / f"{name}.png"
    cv2.imwrite(str(path), mask)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-zip", type=Path, required=True)
    ap.add_argument("--scenes", type=Path, default=ROOT / "work/datasets/xyzibd_kp5")
    ap.add_argument("--out", type=Path, default=ROOT / "work/kp5_masks/obj_000017")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--width", type=int, default=1440)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--part", type=int, default=17)
    a = ap.parse_args()
    parts = pv2.load_parts(a.models_zip)
    cv2.setNumThreads(1)
    pv2.render.rasterize(np.zeros((3, 2)), np.ones(3), np.array([[0, 1, 2]]), np.zeros(1, dtype=np.uint8), 1, 1, 0, 0)
    for split in a.splits:
        (a.out / split).mkdir(parents=True, exist_ok=True)
    tasks = []
    for split in a.splits:
        for ann in sorted((a.scenes / "annotations" / split).glob("*.json")):
            rec = json.loads(ann.read_text(encoding="utf-8"))
            if not any(ob["obj_id"] == a.part for ob in rec["objects"]):
                continue
            tasks.append((rec["scene_id"], split, ann.stem))
    print("scenes with part", len(tasks), flush=True)
    start = time.monotonic()
    done = 0
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for path in pool.map(lambda t: mask_for(t[0], t[1], a.out, parts, a.width, a.height,
                                                a.seed, pv2.Profile(), a.part), tasks):
            done += 1
            if done % 100 == 0:
                print(done, round(time.monotonic() - start, 1), "s", flush=True)
    print("done", done, round(time.monotonic() - start, 1), "s", flush=True)


if __name__ == "__main__":
    main()
