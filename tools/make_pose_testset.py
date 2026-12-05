"""Build the independent 200-frames-per-level pose test set (occlusion-synthesised where needed)."""
import argparse
import json
import random
import zipfile
from pathlib import Path

import cv2
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
DATA_ZIP = ROOT / "pose-pilot-src" / "xyzibd-gear-dataset-v1.zip"
MODELS_ZIP = ROOT / "datasets_xyzibd" / "xyzibd_models.zip"
LABEL = "obj_000002"


def load_annotations(zf):
    frames = []
    for name in sorted(n for n in zf.namelist() if n.startswith("gear/annotations/test/") and n.endswith(".json")):
        ann = json.loads(zf.read(name))
        frames.append(ann)
    return frames


def silhouette(mesh, k, r, t, shape):
    vertices = np.asarray(mesh.vertices, dtype=np.float64) @ np.asarray(r).T + np.asarray(t)
    image = vertices @ k.T
    uv = image[:, :2] / image[:, 2:3]
    mask = np.zeros(shape[:2], np.uint8)
    hull = cv2.convexHull(np.round(uv).astype(np.int32))
    cv2.fillPoly(mask, [hull], 1)
    return mask


def paste_occluder(image, target_mask, rng, occluders):
    crop, scale = occluders[rng.randrange(len(occluders))]
    h, w = crop.shape[:2]
    k = scale
    crop = cv2.resize(crop, (max(8, int(w * k)), max(8, int(h * k))))
    ys, xs = np.nonzero(target_mask)
    if len(xs) == 0:
        return None
    cx, cy = int(rng.choice(xs)), int(rng.choice(ys))
    x0 = cx - crop.shape[1] // 2 + rng.randint(-20, 20)
    y0 = cy - crop.shape[0] // 2 + rng.randint(-20, 20)
    x0 = max(0, min(image.shape[1] - crop.shape[1], x0))
    y0 = max(0, min(image.shape[0] - crop.shape[0], y0))
    image[y0:y0 + crop.shape[0], x0:x0 + crop.shape[1]] = crop
    return (x0, y0, x0 + crop.shape[1], y0 + crop.shape[0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "pose-test-200")
    parser.add_argument("--per-level", type=int, default=200)
    parser.add_argument("--tolerance", type=float, default=2.5)
    parser.add_argument("--seed", type=int, default=20261205)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    with zipfile.ZipFile(DATA_ZIP) as zf:
        frames = load_annotations(zf)
        models = json.loads(zipfile.ZipFile(MODELS_ZIP).read("models_eval/models_info.json"))["2"]
        tmp_ply = ROOT / ".tmp" / "obj_000002.ply"
        tmp_ply.parent.mkdir(exist_ok=True)
        with zipfile.ZipFile(MODELS_ZIP) as mz:
            ply_bytes = mz.read("models/obj_000002.ply")
        tmp_ply.write_bytes(ply_bytes)
        mesh = trimesh.load(str(tmp_ply), force="mesh")

        # occluder crops: gear instances from test frames
        occluders = []
        for ann in frames[::5]:
            image = cv2.imdecode(np.frombuffer(zf.read("gear/" + ann["image"]), np.uint8), cv2.IMREAD_COLOR)
            for obj in ann["objects"]:
                if obj["visible_fraction"] < 0.9:
                    continue
                x, y, w, h = obj["bbox_xywh"]
                crop = image[max(0, y):y + h, max(0, x):x + w]
                if crop.size:
                    occluders.append((crop, rng.uniform(0.6, 1.2)))
        print("occluders:", len(occluders))

        out = args.out
        if out.exists():
            raise SystemExit(f"{out} exists")
        (out / "examples").mkdir(parents=True)

        plan = {100: [], 75: [], 50: [], 25: []}
        for ann in frames:
            for level in plan:
                best = min(ann["objects"], key=lambda o: abs(o["visible_fraction"] * 100 - level))
                if abs(best["visible_fraction"] * 100 - level) <= args.tolerance:
                    plan[level].append((ann, best))
        for level, items in plan.items():
            print(level, len(items))

        entries = []
        counter = 0
        for level in (100, 75, 50, 25):
            natural = plan[level][: args.per_level]
            made = 0
            for ann, obj in natural:
                image = cv2.imdecode(np.frombuffer(zf.read("gear/" + ann["image"]), np.uint8), cv2.IMREAD_COLOR)
                frame_id = f"t{level}_{counter:04d}"
                counter += 1
                target = out / "examples" / frame_id
                (target / "inputs").mkdir(parents=True)
                (target / "meshes" / LABEL).mkdir(parents=True)
                cv2.imwrite(str(target / "image_rgb.png"), image)
                (target / "camera_data.json").write_text(json.dumps({"K": ann["K"], "resolution": [ann["height"], ann["width"]]}))
                bbox = [obj["bbox_xywh"][0], obj["bbox_xywh"][1],
                        obj["bbox_xywh"][0] + obj["bbox_xywh"][2], obj["bbox_xywh"][1] + obj["bbox_xywh"][3]]
                (target / "inputs" / "object_data.json").write_text(json.dumps([{"label": LABEL, "bbox_modal": bbox}]))
                (target / "meshes" / LABEL / f"{LABEL}.ply").write_bytes(ply_bytes)
                entries.append(dict(frame_id=frame_id, visibility_level=level, visibility=round(obj["visible_fraction"] * 100, 2),
                                    label=LABEL, bbox_xyxy=bbox, R=obj["R"], t_mm=obj["t_mm"], source=Path(ann["image"]).stem))
                made += 1

            # synthesise the rest by occluding targets that are more visible
            pool = [item for lv in (100, 75, 50, 25) if lv > level for item in plan[lv]]
            rng.shuffle(pool)
            attempt = 0
            while made < args.per_level and attempt < len(pool) * 4:
                ann, obj = pool[attempt % len(pool)]
                attempt += 1
                base_vis = obj["visible_fraction"]
                if base_vis * 100 <= level + args.tolerance:
                    continue
                image = cv2.imdecode(np.frombuffer(zf.read("gear/" + ann["image"]), np.uint8), cv2.IMREAD_COLOR)
                k = np.array(ann["K"], dtype=np.float64).reshape(3, 3)
                mask = silhouette(mesh, k, np.array(obj["R"]), np.array(obj["t_mm"]), image.shape)
                area0 = int(mask.sum())
                if area0 < 200:
                    continue
                target_frac = level / (base_vis * 100)
                covered = np.zeros_like(mask)
                tries = 0
                while mask.sum() > area0 * target_frac and tries < 40:
                    box = paste_occluder(image, mask, rng, occluders)
                    tries += 1
                    if not box:
                        continue
                    x0, y0, x1, y1 = box
                    covered[y0:y1, x0:x1] = 1
                    mask = mask & (1 - covered)
                remaining = mask.copy()
                if remaining.sum() < area0 * 0.05:
                    continue
                ys, xs = np.nonzero(remaining)
                x0, x1 = int(xs.min()), int(xs.max()) + 1
                y0, y1 = int(ys.min()), int(ys.max()) + 1
                vis = base_vis * remaining.sum() / area0
                if abs(vis * 100 - level) > args.tolerance * 1.6:
                    continue
                frame_id = f"t{level}_{counter:04d}"
                counter += 1
                target = out / "examples" / frame_id
                (target / "inputs").mkdir(parents=True)
                (target / "meshes" / LABEL).mkdir(parents=True)
                cv2.imwrite(str(target / "image_rgb.png"), image)
                (target / "camera_data.json").write_text(json.dumps({"K": ann["K"], "resolution": [ann["height"], ann["width"]]}))
                (target / "inputs" / "object_data.json").write_text(
                    json.dumps([{"label": LABEL, "bbox_modal": [x0, y0, max(x1, x0 + 4), max(y1, y0 + 4)]}]))
                (target / "meshes" / LABEL / f"{LABEL}.ply").write_bytes(ply_bytes)
                entries.append(dict(frame_id=frame_id, visibility_level=level, visibility=round(float(vis) * 100, 2),
                                    label=LABEL, bbox_xyxy=[x0, y0, max(x1, x0 + 4), max(y1, y0 + 4)],
                                    R=obj["R"], t_mm=obj["t_mm"], source=Path(ann["image"]).stem, synthesised=True))
                made += 1
            print(level, "frames:", made)

    (args.out / "manifest.json").write_text(json.dumps({
        "shared_bbox_source": "visible part (natural or synthesised occlusion)",
        "split": "test",
        "tolerance_percentage_points": args.tolerance,
        "models_info": models,
        "frames": entries,
    }, indent=1), encoding="utf-8")
    print("total frames:", len(entries))


if __name__ == "__main__":
    main()
