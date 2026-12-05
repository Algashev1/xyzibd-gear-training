"""Prepare and score a shared-box RGB pose comparison on held-out gear frames."""

import argparse
import csv
import json
import os
import random
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation


LABEL = "obj_000002"
LEVELS = (100, 75, 50, 25)


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def select_frames(archive, count, tolerance):
    groups = {level: {} for level in LEVELS}
    for member in sorted(archive.namelist()):
        if not member.startswith("gear/annotations/test/") or not member.endswith(".json"):
            continue
        frame = json.loads(archive.read(member))
        for obj in frame["objects"]:
            if obj["class_id"] not in (2, "2", LABEL) or obj.get("R") is None or obj.get("t_mm") is None:
                continue
            visibility = 100 * obj["visible_fraction"]
            level = min(LEVELS, key=lambda val: abs(val - visibility))
            if abs(level - visibility) > tolerance:
                continue
            previous = groups[level].get(member)
            if previous is None or abs(visibility - level) < abs(previous[1] - level):
                groups[level][member] = (obj, visibility, frame)
    # Allocate the scarce levels first and include each image only once.
    selected = []
    used = set()
    rng = random.Random(42)
    available = {level: len(rows) for level, rows in groups.items()}
    for level in sorted(LEVELS, key=available.get):
        population = sorted(groups[level].keys() - used)
        if len(population) < count:
            raise ValueError(f"{level}%: {len(population)} unique frames available, {count} requested. "
                             f"Per-level counts before allocation: {available}")
        for key in rng.sample(population, count):
            used.add(key)
            selected.append((level, groups[level][key]))
    return sorted(selected, key=lambda row: (-row[0], row[1][2]["image"])), available


def prepare(args):
    if args.per_level < 1 or not 0 <= args.tolerance < 12.5:
        raise ValueError("Require a positive sample size and a tolerance in [0, 12.5) percentage points.")
    manifest = []
    with ZipFile(args.dataset) as data, ZipFile(args.models) as models:
        chosen, available = select_frames(data, args.per_level, args.tolerance)
        mesh = models.read(f"models/{LABEL}.ply")
        object_info = json.loads(models.read("models_eval/models_info.json"))["2"]
        args.out.mkdir(parents=True, exist_ok=False)
        for level, (obj, visible, frame) in chosen:
            frame_id = Path(frame["image"]).stem
            target = args.out / "examples" / frame_id
            target.mkdir(parents=True)
            x, y, w, h = obj["bbox_xywh"]
            box = [max(0, x), max(0, y), min(frame["width"], x + w), min(frame["height"], y + h)]
            if box[2] <= box[0] or box[3] <= box[1]:
                raise ValueError(f"Empty shared detection for {frame_id}")
            with data.open("gear/" + frame["image"]) as source, Image.open(source) as image:
                if image.size != (frame["width"], frame["height"]):
                    raise ValueError(f"Image and metadata resolutions differ for {frame_id}")
                image.convert("RGB").save(target / "image_rgb.png")
            save_json(target / "camera_data.json", {"K": frame["K"],
                                                    "resolution": [frame["height"], frame["width"]]})
            save_json(target / "inputs" / "object_data.json", [{"label": LABEL, "bbox_modal": box}])
            mesh_path = target / "meshes" / LABEL / f"{LABEL}.ply"
            mesh_path.parent.mkdir(parents=True)
            mesh_path.write_bytes(mesh)
            manifest.append(dict(frame_id=frame_id, visibility_level=level, visibility=visible,
                                 label=LABEL, bbox_xyxy=box, R=obj["R"], t_mm=obj["t_mm"]))
    save_json(args.out / "manifest.json", {"shared_bbox_source": "ground_truth_visible",
                                         "split": "test", "tolerance_percentage_points": args.tolerance,
                                         "available_frames": available, "models_info": object_info,
                                         "frames": manifest})
    print(f"Prepared {len(manifest)} distinct RGB frames. Available by level: {available}")


def megapose_predictions(workspace, frames):
    predictions = {}
    for frame in frames:
        frame_id = frame["frame_id"]
        path = workspace / "examples" / frame_id / "outputs" / "object_data.json"
        if not path.is_file():
            raise ValueError(f"Missing completed MegaPose output for {frame_id}")
        rows = json.loads(path.read_text(encoding="utf-8"))
        match = [row for row in rows if row["label"] == LABEL]
        if not match:
            predictions[frame_id] = None
            continue
        if len(match) != 1:
            raise ValueError(f"Expected one MegaPose output for {frame_id}")
        quat, translation_m = match[0]["TWO"]
        predictions[frame_id] = {"R": Rotation.from_quat(quat).as_matrix(),
                                 "t_mm": np.asarray(translation_m) * 1000}
    return predictions


def run_megapose(args):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("The reference MegaPose inference script requires a CUDA-enabled environment.")
    manifest = json.loads((args.workspace / "manifest.json").read_text(encoding="utf-8"))
    env = {**os.environ, "MEGAPOSE_DATA_DIR": str(args.workspace.resolve())}
    for frame in manifest["frames"]:
        frame_id = frame["frame_id"]
        output = args.workspace / "examples" / frame_id / "outputs" / "object_data.json"
        if output.is_file():
            continue
        subprocess.run([sys.executable, "-m", "megapose.scripts.run_inference_on_example",
                        frame_id, "--run-inference", "--model", "megapose-1.0-RGB"],
                       env=env, check=True)
        if not output.is_file():
            raise RuntimeError(f"MegaPose exited without writing a prediction file for {frame_id}.")


def score(args):
    manifest = json.loads((args.workspace / "manifest.json").read_text(encoding="utf-8"))
    frames = manifest["frames"]
    info = manifest["models_info"]
    if info.get("symmetries_continuous"):
        raise ValueError("This evaluator covers only the gear's discrete symmetries.")
    symmetries = [np.eye(4)] + [np.asarray(s).reshape(4, 4) for s in info.get("symmetries_discrete", [])]
    if any(not np.allclose(s[:3, 3], 0) for s in symmetries):
        raise ValueError("Translation metric assumes zero-translation object symmetries.")
    baseline = megapose_predictions(args.workspace, frames)
    ours = json.loads(args.ours.read_text(encoding="utf-8"))
    if set(ours) != {f["frame_id"] for f in frames}:
        raise ValueError("Supply one pose or explicit null for every frame of the shared-box manifest.")
    rows = []
    for frame in frames:
        item = {"frame_id": frame["frame_id"], "visibility_level": frame["visibility_level"]}
        for method, poses in (("ours", ours), ("megapose", baseline)):
            pose = poses[frame["frame_id"]]
            angle, distance = None, None
            if pose is not None:
                R = np.asarray(pose["R"], dtype=float).reshape(3, 3)
                t = np.asarray(pose["t_mm"], dtype=float).reshape(3)
                if not np.isfinite(t).all() or t[2] <= 0 or not np.allclose(R.T @ R, np.eye(3), atol=1e-4) or not np.isclose(np.linalg.det(R), 1):
                    raise ValueError(f"Invalid {method} pose for {frame['frame_id']}")
                R_gt = np.asarray(frame["R"]).reshape(3, 3)
                cosine = max((np.trace(R.T @ R_gt @ s[:3, :3]) - 1) / 2 for s in symmetries)
                angle = float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
                distance = float(np.linalg.norm(t - np.asarray(frame["t_mm"]).reshape(3)))
            item[f"{method}_deg"] = angle
            item[f"{method}_mm"] = distance
        rows.append(item)
    with (args.workspace / "paired_errors.csv").open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for level in LEVELS:
        group = [r for r in rows if r["visibility_level"] == level]
        for method in ("ours", "megapose"):
            solved = [r for r in group if r[f"{method}_deg"] is not None]
            medians = [float(np.median([r[f"{method}_{unit}"] for r in solved]))
                       for unit in ("deg", "mm")] if solved else [None, None]
            print(level, method, f"solved {len(solved)}/{len(group)}, median [deg, mm]: {medians}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_cmd = commands.add_parser("prepare")
    for arg in ("dataset", "models", "out"):
        prepare_cmd.add_argument(f"--{arg}", type=Path, required=True)
    prepare_cmd.add_argument("--per-level", type=int, required=True)
    prepare_cmd.add_argument("--tolerance", type=float, default=2.5)
    prepare_cmd.set_defaults(run=prepare)
    inference_cmd = commands.add_parser("run-megapose")
    inference_cmd.add_argument("--workspace", type=Path, required=True)
    inference_cmd.set_defaults(run=run_megapose)
    score_cmd = commands.add_parser("score")
    score_cmd.add_argument("--workspace", type=Path, required=True)
    score_cmd.add_argument("--ours", type=Path, required=True)
    score_cmd.set_defaults(run=score)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
