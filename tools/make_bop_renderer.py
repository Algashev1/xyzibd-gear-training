"""Generate a self-consistent BOP-style dataset straight from the scene renderer.

Unlike tools/make_bop_xyzibd.py (which re-renders geometry on top of pre-existing images), this
tool renders every scene once and writes the image, the visible masks, the amodal masks, the depth
and the XYZ crops from that single buffer, so the targets cannot disagree with the pixels.
"""
import argparse
import json
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gear_training.render_dataset import (  # noqa: E402
    CLASS, load_gear, prepare_scene, rasterize, render_scene,
)

MODELS_ZIP = ROOT / "datasets_xyzibd" / "xyzibd_models.zip"
OBJ_ID = 2
OBJ_NAME = "obj_000002"
WIDTH, HEIGHT = 640, 480


def scene_to_bop(index, split_dir, scene_dir, model, rng, quality):
    scene, k, tray = prepare_scene(rng, model, WIDTH, HEIGHT)
    # per-instance albedo jitter so flat part colours do not repeat across the dataset
    jittered = []
    for entry in scene:
        r0, t0, vertices0, uv0, lo0, hi0, colors0 = entry
        gain = float(rng.uniform(0.80, 1.20))
        offset = float(rng.uniform(-14, 14))
        colors_new = np.clip(colors0.astype(np.float32) * gain + offset, 0, 255).astype(np.uint8)
        jittered.append((r0, t0, vertices0, uv0, lo0, hi0, colors_new))
    image, instance, amodal = render_scene(jittered, model, tray)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    # per-instance colour tint, so parts are not all neutral grey
    for idx in range(len(jittered)):
        mask = instance == idx
        if not mask.any():
            continue
        tint = rng.uniform(0.9, 1.1, size=(3,))
        image[mask] = np.clip(image[mask].astype(np.float32) * tint, 0, 255).astype(np.uint8)
    if rng.random() < 0.6:
        image = cv2.GaussianBlur(image, (0, 0), rng.uniform(0.35, 1.05))
    image = np.clip(image.astype(np.float32) * rng.uniform(0.92, 1.08) + rng.uniform(-8, 8), 0, 255)
    noise = rng.normal(0, rng.uniform(0.8, 3.2), image.shape)
    image = np.clip(image + noise, 0, 255).astype(np.uint8)
    cv2.imwrite(str(scene_dir / "rgb" / "000001.png"), image, [cv2.IMWRITE_PNG_COMPRESSION, 3])

    xyz_dir = split_dir / "xyz_crop" / scene_dir.name
    xyz_dir.mkdir(parents=True, exist_ok=True)
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH]
    gts, infos = [], []
    for item_i, (r, t, vertices, uv, lo, hi, colors) in enumerate(scene):
        visible = instance == item_i
        if visible.sum() < 30:
            continue
        visible_shown = int(visible.sum())
        if visible_shown / max(1, int(amodal[item_i])) < 0.1:
            continue
        # Number instances by their position among the kept ones, so mask file names always match
        # the entries written into scene_gt.json.
        out_i = len(gts)
        x0, y0 = lo
        x1, y1 = hi
        depth, _ = rasterize(uv, vertices[:, 2], model.faces, colors, x1 - x0, y1 - y0, x0, y0)
        full = np.isfinite(depth)
        depth_m = np.where(full, depth, 0.0) / 1000.0
        # XYZ only on the pixels this instance actually owns in the rendered image.
        xyz_map = np.zeros((HEIGHT, WIDTH, 3), np.float32)
        z_full = np.zeros((HEIGHT, WIDTH), np.float32)
        z_full[y0:y1, x0:x1] = depth_m
        xyz_map[..., 0] = (xx - k[0, 2]) / k[0, 0] * z_full
        xyz_map[..., 1] = (yy - k[1, 2]) / k[1, 1] * z_full
        xyz_map[..., 2] = z_full
        xyz_map[~visible] = 0.0

        ys, xs = np.nonzero(visible)
        bx0, bx1 = int(xs.min()), int(xs.max())
        by0, by1 = int(ys.min()), int(ys.max())
        with (xyz_dir / f"000001_{out_i:06d}-xyz.pkl").open("wb") as handle:
            pickle.dump({"xyxy": [bx0, by0, bx1, by1], "xyz_crop": xyz_map[by0:by1 + 1, bx0:bx1 + 1]}, handle)
        cv2.imwrite(str(scene_dir / "mask_visib" / f"000001_{out_i:06d}.png"), (visible * 255).astype(np.uint8))
        cv2.imwrite(str(scene_dir / "mask" / f"000001_{out_i:06d}.png"), (full * 255).astype(np.uint8))

        ys2, xs2 = np.nonzero(full)
        bbox_obj = [int(xs2.min()), int(ys2.min()), int(xs2.max() - xs2.min() + 1), int(ys2.max() - ys2.min() + 1)]
        bbox_visib = [bx0, by0, bx1 - bx0 + 1, by1 - by0 + 1]
        gts.append({"obj_id": OBJ_ID, "cam_R_m2c": np.asarray(r, float).reshape(-1).tolist(),
                    "cam_t_m2c": np.asarray(t, float).reshape(3).tolist()})
        infos.append({"bbox_obj": bbox_obj, "bbox_visib": bbox_visib,
                      "px_count_all": int(full.sum()), "px_count_valid": visible_shown,
                      "px_count_visib": visible_shown,
                      "visib_fract": float(visible_shown) / float(max(1, int(amodal[item_i])))})
    if not gts:
        return 0
    (scene_dir / "scene_gt.json").write_text(json.dumps({"1": gts}), encoding="utf-8")
    (scene_dir / "scene_gt_info.json").write_text(json.dumps({"1": infos}), encoding="utf-8")
    (scene_dir / "scene_camera.json").write_text(
        json.dumps({"1": {"cam_K": np.asarray(k, float).reshape(-1).tolist(), "depth_scale": 1.0}}),
        encoding="utf-8")
    return len(gts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "datasets" / "BOP_DATASETS" / "xyzibd")
    parser.add_argument("--train", type=int, default=2400)
    parser.add_argument("--test", type=int, default=300)
    parser.add_argument("--seed", type=int, default=90210)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    gear = load_gear(MODELS_ZIP)
    models_dir = args.out / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    import zipfile
    with zipfile.ZipFile(MODELS_ZIP) as zf:
        (models_dir / f"{OBJ_NAME}.ply").write_bytes(zf.read(f"models/{OBJ_NAME}.ply"))
        info = json.loads(zf.read("models_eval/models_info.json"))[str(OBJ_ID)]
    for folder in (models_dir, args.out / "models_eval"):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "models_info.json").write_text(json.dumps({str(OBJ_ID): info}, indent=1), encoding="utf-8")
    (args.out / "models_eval" / f"{OBJ_NAME}.ply").write_bytes((models_dir / f"{OBJ_NAME}.ply").read_bytes())

    def build(job):
        split_name, split_dir, index, seed = job
        scene_dir = split_dir / f"{index:06d}"
        for sub in ("rgb", "mask", "mask_visib"):
            (scene_dir / sub).mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
        return index, scene_to_bop(index, split_dir, scene_dir, gear, rng, 92)

    jobs = []
    for index in range(1, args.train + 1):
        jobs.append(("train", args.out / "train_pbr", index, args.seed))
    for index in range(1, args.test + 1):
        jobs.append(("test", args.out / "test", index, args.seed + 1))
    total = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for count, (index, written) in enumerate(pool.map(build, jobs), 1):
            total += written
            if count % 200 == 0:
                print(f"{count}/{len(jobs)} scenes, {total} instances", flush=True)
    print("done", len(jobs), "scenes", total, "instances")


if __name__ == "__main__":
    main()
