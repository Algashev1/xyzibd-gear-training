"""Convert the synthetic gear dataset (dataset-v1) to a BOP-style layout for GDR-Net."""
import argparse
import json
import pickle
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gear_training.render_dataset import rasterize

ROOT = Path(__file__).resolve().parents[1]
DATA_ZIP = ROOT / "pose-pilot-src" / "xyzibd-gear-dataset-v1.zip"
MODELS_ZIP = ROOT / "datasets_xyzibd" / "xyzibd_models.zip"
OBJ_ID = 2
OBJ_NAME = "obj_000002"


def load_mesh():
    with zipfile.ZipFile(MODELS_ZIP) as mz:
        ply = mz.read(f"models/{OBJ_NAME}.ply")
        info = json.loads(mz.read("models_eval/models_info.json"))[str(OBJ_ID)]
    tmp = ROOT / ".tmp" / f"{OBJ_NAME}.ply"
    tmp.parent.mkdir(exist_ok=True)
    tmp.write_bytes(ply)
    mesh = trimesh.load(str(tmp), force="mesh")
    return np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces, np.int32), info


def project(vertices, k, r, t):
    cam = vertices @ np.asarray(r).T + np.asarray(t)
    img = cam @ k.T
    uv = img[:, :2] / img[:, 2:3]
    return uv, cam[:, 2]


def render_instance(vertices, faces, k, r, t, shape, bbox_xywh):
    uv, z = project(vertices, k, r, t)
    x, y, w, h = bbox_xywh
    x0 = max(0, int(x) - 5)
    y0 = max(0, int(y) - 5)
    x1 = min(shape[1], int(x + w) + 5)
    y1 = min(shape[0], int(y + h) + 5)
    if x1 <= x0 or y1 <= y0:
        return None, None
    depth, _ = rasterize(uv, z, faces, np.zeros(len(faces), np.uint8), x1 - x0, y1 - y0, x0, y0)
    full = np.full(shape, np.inf)
    full[y0:y1, x0:x1] = depth
    return full, (x0, y0, x1, y1)


def convert(split_names, out_root, limit, seed=0):
    rng = np.random.default_rng(seed)
    vertices, faces, info = load_mesh()
    models_dir = out_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(MODELS_ZIP) as mz:
        (models_dir / f"{OBJ_NAME}.ply").write_bytes(mz.read(f"models/{OBJ_NAME}.ply"))
    (out_root / "models_eval").mkdir(exist_ok=True)
    (out_root / "models" / "models_info.json").write_text(json.dumps({str(OBJ_ID): info}, indent=1))
    (out_root / "models_eval" / "models_info.json").write_text(json.dumps({str(OBJ_ID): info}, indent=1))

    with zipfile.ZipFile(DATA_ZIP) as zf:
        names = sorted(n for n in zf.namelist() if n.startswith("gear/annotations/") and n.endswith(".json"))
        splits = {}
        for name in names:
            split = name.split("/")[2]
            splits.setdefault(split, []).append(name)
        for split, target_dir in split_names.items():
            files = splits.get(split, [])
            rng.shuffle(files)
            if limit:
                files = files[:limit]
            scene_root = out_root / target_dir
            scene_gt, scene_cam, scene_info = {}, {}, {}
            for index, name in enumerate(files):
                ann = json.loads(zf.read(name))
                image = cv2.imdecode(np.frombuffer(zf.read("gear/" + ann["image"]), np.uint8), cv2.IMREAD_COLOR)
                image = cv2.resize(image, (640, 480))
                h, w = image.shape[:2]
                k = np.array(ann["K"], np.float64).reshape(3, 3)
                scale = 640.0 / 720.0
                k[0, 0] *= scale; k[1, 1] *= scale; k[0, 2] *= scale; k[1, 2] *= scale
                im_id = index + 1
                scene_id = index + 1
                scene_dir = scene_root / f"{scene_id:06d}"
                (scene_dir / "rgb").mkdir(parents=True, exist_ok=True)
                (scene_dir / "depth").mkdir(exist_ok=True)
                (scene_dir / "mask").mkdir(exist_ok=True)
                (scene_dir / "mask_visib").mkdir(exist_ok=True)

                cv2.imwrite(str(scene_dir / "rgb" / f"{im_id:06d}.png"), image)
                # pass 1: render every instance, keep per-instance depth/mask for a true z-buffer
                rendered = []
                for obj in ann["objects"]:
                    r = np.array(obj["R"], np.float64)
                    t = np.array(obj["t_mm"], np.float64)
                    full, _ = render_instance(vertices, faces, k, r, t, (h, w), obj["bbox_xywh"])
                    if full is None:
                        continue
                    mask = np.isfinite(full)
                    if mask.sum() < 50:
                        continue
                    rendered.append({"r": r, "t": t, "depth": full, "mask": mask})
                if not rendered:
                    continue
                stack = np.stack([item["depth"] for item in rendered])
                nearest = np.argmin(stack, axis=0)
                depth_total = np.min(stack, axis=0)
                yy, xx = np.mgrid[0:h, 0:w]
                xyz_dir = scene_root / "xyz_crop" / f"{scene_id:06d}"
                xyz_dir.mkdir(parents=True, exist_ok=True)
                gts, infos = [], []
                for item_i, item in enumerate(rendered):
                    r, t = item["r"], item["t"]
                    mask_full = item["mask"]
                    # visible = closest surface at this pixel belongs to this instance
                    mask_visib = mask_full & (nearest == item_i)
                    if mask_visib.sum() < 30:
                        continue
                    out_i = len(gts)
                    full_depth = np.where(mask_visib, item["depth"], 0.0) / 1000.0
                    xyz_map = np.zeros((h, w, 3), np.float32)
                    xyz_map[..., 0] = (xx - k[0, 2]) / k[0, 0] * full_depth
                    xyz_map[..., 1] = (yy - k[1, 2]) / k[1, 1] * full_depth
                    xyz_map[..., 2] = full_depth
                    ys0, xs0 = np.nonzero(mask_visib)
                    y0, y1b = int(ys0.min()), int(ys0.max()) + 1
                    x0, x1b = int(xs0.min()), int(xs0.max()) + 1
                    with (xyz_dir / f"{im_id:06d}_{out_i:06d}-xyz.pkl").open("wb") as handle:
                        pickle.dump({"xyxy": [x0, y0, x1b - 1, y1b - 1], "xyz_crop": xyz_map[y0:y1b, x0:x1b]}, handle)
                    cv2.imwrite(str(scene_dir / "mask" / f"{im_id:06d}_{out_i:06d}.png"), (mask_full * 255).astype(np.uint8))
                    cv2.imwrite(str(scene_dir / "mask_visib" / f"{im_id:06d}_{out_i:06d}.png"), (mask_visib * 255).astype(np.uint8))
                    ys, xs = np.nonzero(mask_visib)
                    bbox_visib = [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]
                    ys, xs = np.nonzero(mask_full)
                    bbox_obj = [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]
                    gts.append({"obj_id": OBJ_ID, "cam_R_m2c": r.reshape(-1).tolist(), "cam_t_m2c": t.tolist()})
                    infos.append({"bbox_obj": bbox_obj, "bbox_visib": bbox_visib,
                                  "px_count_all": int(mask_full.sum()),
                                  "px_count_valid": int(mask_visib.sum()),
                                  "px_count_visib": int(mask_visib.sum()),
                                  "visib_fract": float(mask_visib.sum()) / float(max(1, mask_full.sum()))})
                if not gts:
                    continue
                depth_mm = np.where(np.isfinite(depth_total), depth_total, 0)
                cv2.imwrite(str(scene_dir / "depth" / f"{im_id:06d}.png"), np.clip(depth_mm, 0, 65535).astype(np.uint16))
                scene_gt = {str(im_id): gts}
                scene_info = {str(im_id): infos}
                scene_cam = {str(im_id): {"cam_K": k.reshape(-1).tolist(), "depth_scale": 1.0}}
                (scene_dir / "scene_gt.json").write_text(json.dumps(scene_gt))
                (scene_dir / "scene_gt_info.json").write_text(json.dumps(scene_info))
                (scene_dir / "scene_camera.json").write_text(json.dumps(scene_cam))
            print(split, "scenes", len(files))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "datasets" / "BOP_DATASETS" / "xyzibd")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    convert({"train": "train_pbr", "test": "test"}, args.out, args.limit)


if __name__ == "__main__":
    main()
