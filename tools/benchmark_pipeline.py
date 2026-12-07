"""Prepare 640x640 frames and benchmark the full pipeline up to a 6D pose (R, t_mm).

Timer boundaries follow the instruction: start after the frame is in memory, before the first
stage; stop when every instance of the frame has a result and the related GPU work is finished.
"""
import argparse
import csv
import hashlib
import json
import platform
import random
import subprocess
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA_ZIP = ROOT / "pose-pilot-src" / "xyzibd-gear-dataset-v1.zip"
LABEL = "obj_000002"
KEYPOINTS = json.loads((ROOT / "paper_ko" / "keypoints_3d.json").read_text(encoding="utf-8"))


def _load_syms():
    import zipfile
    path = ROOT / "datasets_xyzibd" / "xyzibd_models.zip"
    if not path.is_file():
        return [np.eye(3)]
    with zipfile.ZipFile(path) as zf:
        info = json.loads(zf.read("models_eval/models_info.json"))["2"]
    return [np.eye(3)] + [np.array(s, dtype=float).reshape(4, 4)[:3, :3] for s in info.get("symmetries_discrete", [])]


SYMS = _load_syms()
OBJECT_POINTS = np.array(KEYPOINTS["points"], dtype=np.float64)


def resize640(image):
    h, w = image.shape[:2]
    scale = 640 / max(h, w)
    small = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))))
    out = np.full((640, 640, 3), 114, np.uint8)
    y, x = (640 - small.shape[0]) // 2, (640 - small.shape[1]) // 2
    out[y:y + small.shape[0], x:x + small.shape[1]] = small
    return out, scale, small.shape[1], small.shape[0], x, y


def prepare(out_dir, count, seed=20261205):
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = []
    with zipfile.ZipFile(DATA_ZIP) as zf:
        anns = [n for n in zf.namelist() if n.startswith("gear/annotations/test/") and n.endswith(".json")]
        anns.sort()
        made = 0
        while made < count:
            name = anns[made % len(anns)]
            ann = json.loads(zf.read(name))
            image = cv2.imdecode(np.frombuffer(zf.read("gear/" + ann["image"]), np.uint8), cv2.IMREAD_COLOR)
            if not ann["objects"]:
                continue
            obj = rng.choice(ann["objects"])
            x, y, w, h = obj["bbox_xywh"]
            cx, cy = x + w / 2, y + h / 2
            size = int(max(w, h) * rng.uniform(2.0, 3.0))
            x0 = int(max(0, min(image.shape[1] - size, cx - size / 2)))
            y0 = int(max(0, min(image.shape[0] - size, cy - size / 2)))
            crop = image[y0:y0 + size, x0:x0 + size]
            if crop.size == 0:
                continue
            frame, scale, sw, sh, padx, pady = resize640(crop)
            frame_name = f"frame_{made:04d}.png"
            cv2.imwrite(str(out_dir / frame_name), frame)
            meta.append({
                "frame_id": f"frame_{made:04d}",
                "file": frame_name,
                "source_annotation": name,
                "x0": x0, "y0": y0, "size": size,
                "scale": scale, "pad_x": padx, "pad_y": pady,
                "K": np.array(ann["K"], dtype=float).reshape(3, 3).tolist(),
                "bbox_xywh": [float(x), float(y), float(w), float(h)],
                "R_gt": np.array(obj["R"], dtype=float).reshape(3, 3).tolist(),
                "t_gt_mm": np.array(obj["t_mm"], dtype=float).reshape(3).tolist(),
            })
            made += 1
    (out_dir / "frames_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("prepared", made, "frames in", out_dir)


def crop_k(meta, bbox):
    """Camera matrix for the 640x640 padded frame and the crop taken from it."""
    k = np.array(meta["K"], dtype=np.float64).reshape(3, 3)
    s, padx, pady = meta["scale"], meta["pad_x"], meta["pad_y"]
    k2 = k.copy()
    k2[0, 0] *= s; k2[1, 1] *= s
    k2[0, 2] = (k[0, 2] - meta["x0"]) * s + padx
    k2[1, 2] = (k[1, 2] - meta["y0"]) * s + pady
    x1, y1, x2, y2 = bbox
    k3 = k2.copy()
    k3[0, 2] -= x1
    k3[1, 2] -= y1
    return k3


def refine_note(object_points, image_points, weights, k, rvec, tvec):
    from scipy.optimize import least_squares

    def residuals(params):
        rv = params[:3].reshape(3, 1)
        tv = params[3:].reshape(3, 1)
        projected, _ = cv2.projectPoints(object_points, rv, tv, k, np.zeros((4, 1)))
        diff = (projected.reshape(-1, 2) - image_points) * np.sqrt(weights)[:, None]
        return diff.reshape(-1)

    params0 = np.concatenate([rvec.reshape(3), tvec.reshape(3)])
    result = least_squares(residuals, params0, method="lm", ftol=1e-8, xtol=1e-8, gtol=1e-8, max_nfev=700)
    return result.x[:3].reshape(3, 1), result.x[3:].reshape(3, 1)


def solve_pose(crop, pose_model, k, imgsz, conf, solver):
    result = pose_model.predict(crop, imgsz=imgsz, conf=0.25, verbose=False)[0]
    if result.keypoints is None or len(result.keypoints) == 0:
        return None, "no_keypoints"
    points = result.keypoints.xy[0].cpu().numpy()
    scores = result.keypoints.conf[0].cpu().numpy() if result.keypoints.conf is not None else np.ones(len(points))
    keep = scores >= conf
    if keep.sum() < 6:
        return None, "few_keypoints"
    image_points = points[keep].astype(np.float64)
    object_points = OBJECT_POINTS[keep]
    weights = scores[keep].astype(np.float64)
    if solver == "note":
        ok, rvec, tvec = cv2.solvePnP(object_points, image_points, k, np.zeros((4, 1)), flags=cv2.SOLVEPNP_EPNP)
        if not ok:
            return None, "epnp_failed"
        rvec, tvec = refine_note(object_points, image_points, weights, k, rvec, tvec)
    else:
        ok, rvec, tvec, _ = cv2.solvePnPRansac(object_points, image_points, k, np.zeros((4, 1)),
                                               flags=cv2.SOLVEPNP_EPNP, reprojectionError=5.0,
                                               iterationsCount=200, confidence=0.99)
        if not ok:
            return None, "pnp_failed"
        rvec, tvec = cv2.solvePnPRefineLM(object_points, image_points, k, np.zeros((4, 1)), rvec, tvec)
    projected, _ = cv2.projectPoints(object_points, rvec, tvec, k, np.zeros((4, 1)))
    err = float(np.median(np.linalg.norm(projected.reshape(-1, 2) - image_points, axis=1)))
    if err > 10.0 or float(tvec[2]) <= 0:
        return None, "invalid_solution"
    r, _ = cv2.Rodrigues(rvec)
    return {"R": r.tolist(), "t_mm": tvec.reshape(3).tolist(), "reproj_px": err,
            "points": int(keep.sum())}, "ok"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--frames", type=Path, default=ROOT / ".tmp" / "bench_frames")
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--detector", type=Path, default=ROOT / "models" / "detect_yolo11s_parts15_v2_best.pt")
    parser.add_argument("--pose", type=Path, default=ROOT / "models" / "pose_yolo11m_v3scratch_best.pt")
    parser.add_argument("--classes", nargs="+", type=int, default=[1, 5, 15])
    parser.add_argument("--solver", choices=("ransac", "note"), default="note")
    parser.add_argument("--conf", type=float, default=0.2)
    parser.add_argument("--margin", type=float, default=0.10)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--check", type=int, default=0, help="validate on N frames against GT poses")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "results" / "latency_frames.csv")
    parser.add_argument("--summary", type=Path, default=ROOT / "docs" / "results" / "latency_summary.csv")
    parser.add_argument("--meta-out", type=Path, default=ROOT / "docs" / "results" / "benchmark_meta.json")
    args = parser.parse_args()

    if args.prepare:
        prepare(args.frames, args.count)
        return

    from ultralytics import YOLO

    torch.backends.cudnn.benchmark = True
    frames = sorted(args.frames.glob("*.png"))[: args.count]
    if not frames:
        raise SystemExit("no frames; run with --prepare first")
    meta_by_id = {item["frame_id"]: item for item in json.loads((args.frames / "frames_meta.json").read_text(encoding="utf-8"))}
    detector = YOLO(str(args.detector))
    pose_model = YOLO(str(args.pose))
    label_index = next(int(k) for k, v in detector.names.items() if v == LABEL)

    rows, checks = [], []
    for class_count in args.classes:
        allowed = set(range(min(class_count, len(detector.names)))) | {label_index}
        for frame in frames[: args.warmup]:
            image = cv2.imread(str(frame))
            det = detector.predict(image, imgsz=640, conf=0.25, verbose=False)[0]
            if det.boxes is not None and len(det.boxes):
                x1, y1, x2, y2 = [int(v) for v in det.boxes.xyxy.cpu().numpy()[0]]
                crop = image[max(0, y1):y2, max(0, x1):x2]
                if crop.size:
                    pose_model.predict(crop, imgsz=256, conf=0.25, verbose=False)
        torch.cuda.synchronize()
        for index, frame in enumerate(frames):
            image = cv2.imread(str(frame))
            start = time.perf_counter()
            result = detector.predict(image, imgsz=640, conf=0.25, verbose=False)[0]
            boxes = []
            if result.boxes is not None and len(result.boxes):
                for box, cls in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.cls.cpu().numpy().astype(int)):
                    if cls in allowed and cls == label_index:
                        boxes.append(box)
            poses, failures = 0, []
            for box in boxes:
                x1, y1, x2, y2 = [int(v) for v in box]
                bw, bh = max(1, x2 - x1), max(1, y2 - y1)
                cx1 = int(max(0, x1 - bw * args.margin)); cy1 = int(max(0, y1 - bh * args.margin))
                cx2 = int(min(image.shape[1], x2 + bw * args.margin)); cy2 = int(min(image.shape[0], y2 + bh * args.margin))
                crop = image[cy1:cy2, cx1:cx2]
                if crop.size == 0:
                    failures.append("empty_crop")
                    continue
                k = crop_k(meta_by_id[frame.stem], (cx1, cy1, cx2, cy2))
                solved, reason = solve_pose(crop, pose_model, k, 256, args.conf, args.solver)
                if solved is None:
                    failures.append(reason)
                else:
                    poses += 1
            torch.cuda.synchronize()
            latency = (time.perf_counter() - start) * 1000
            if poses:
                status = "issued"
            elif boxes:
                status = "pose_failed"
            else:
                status = "no_detection"
            rows.append({"frame_id": frame.stem, "config": f"classes_{class_count}", "latency_ms": round(latency, 3),
                         "detections": len(boxes), "poses": poses, "status": status,
                         "failure": ",".join(sorted(set(failures))) if failures else "",
                         "discard": index < args.warmup})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = []
    for class_count in args.classes:
        subset = [r for r in rows if r["config"] == f"classes_{class_count}" and not r["discard"]]
        lat = np.array([r["latency_ms"] for r in subset])
        total = lat.sum() / 1000
        instances = sum(r["detections"] for r in subset)
        solved = sum(r["poses"] for r in subset)
        with_pose = sum(1 for r in subset if r["poses"] > 0)
        summary.append({
            "config": f"classes_{class_count}", "frames": len(subset),
            "throughput_fps": round(len(subset) / total, 1),
            "median_ms": round(float(np.median(lat)), 2),
            "p95_ms": round(float(np.percentile(lat, 95)), 2),
            "share_le_40ms": round(float((lat <= 40).mean()) * 100, 1),
            "frames_with_pose": with_pose,
            "frames_with_pose_pct": round(with_pose / len(subset) * 100, 1) if len(subset) else 0.0,
            "instances": instances, "solved_instances": solved,
            "solved_instance_pct": round(solved / instances * 100, 1) if instances else 0.0,
        })
    with args.summary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    meta = {
        "config": {"classes": args.classes, "solver": args.solver, "conf": args.conf, "margin": args.margin,
                   "warmup": args.warmup, "imgsz_detector": 640, "imgsz_pose": 256, "batch": 1,
                   "frames": len(frames)},
        "weights": {p.name: {"sha256": sha256(p), "bytes": p.stat().st_size} for p in (args.detector, args.pose)},
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    try:
        meta["git_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        meta["git_commit"] = "unknown"
    args.meta_out.write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))

    if args.check:
        for frame in frames[: args.check]:
            meta_item = meta_by_id[frame.stem]
            image = cv2.imread(str(frame))
            result = detector.predict(image, imgsz=640, conf=0.25, verbose=False)[0]
            if result.boxes is None or not len(result.boxes):
                checks.append({"frame_id": frame.stem, "status": "no_detection"})
                continue
            boxes = result.boxes.xyxy.cpu().numpy()
            bx, by, bw0, bh0 = meta_item["bbox_xywh"]
            s, padx, pady = meta_item["scale"], meta_item["pad_x"], meta_item["pad_y"]
            gt_box = np.array([(bx - meta_item["x0"]) * s + padx, (by - meta_item["y0"]) * s + pady,
                               (bx + bw0 - meta_item["x0"]) * s + padx, (by + bh0 - meta_item["y0"]) * s + pady])
            def iou(a, b):
                xa1, ya1, xa2, ya2 = a; xb1, yb1, xb2, yb2 = b
                iw = max(0.0, min(xa2, xb2) - max(xa1, xb1)); ih = max(0.0, min(ya2, yb2) - max(ya1, yb1))
                inter = iw * ih
                ua = (xa2 - xa1) * (ya2 - ya1) + (xb2 - xb1) * (yb2 - yb1) - inter
                return inter / ua if ua > 0 else 0.0
            best = int(np.argmax([iou(b, gt_box) for b in boxes]))
            x1, y1, x2, y2 = [int(v) for v in boxes[best]]
            bw, bh = max(1, x2 - x1), max(1, y2 - y1)
            cx1 = int(max(0, x1 - bw * args.margin)); cy1 = int(max(0, y1 - bh * args.margin))
            cx2 = int(min(image.shape[1], x2 + bw * args.margin)); cy2 = int(min(image.shape[0], y2 + bh * args.margin))
            k = crop_k(meta_item, (cx1, cy1, cx2, cy2))
            solved, reason = solve_pose(image[cy1:cy2, cx1:cx2], pose_model, k, 256, args.conf, args.solver)
            if solved is None:
                checks.append({"frame_id": frame.stem, "status": reason})
                continue
            r = np.array(solved["R"]); t = np.array(solved["t_mm"])
            gt_r = np.array(meta_item["R_gt"]); gt_t = np.array(meta_item["t_gt_mm"])
            raw = float(np.degrees(np.arccos(np.clip((np.trace(r @ gt_r.T) - 1) / 2, -1, 1))))
            ang = min(float(np.degrees(np.arccos(np.clip((np.trace(r @ (gt_r @ s).T) - 1) / 2, -1, 1))))
                      for s in [np.eye(3)] + SYMS)
            checks.append({"frame_id": frame.stem, "status": "ok", "rot_deg": round(ang, 2), "rot_raw_deg": round(raw, 2),
                           "trans_mm": round(float(np.linalg.norm(t - gt_t)), 2),
                           "reproj_px": round(solved["reproj_px"], 2)})
        check_path = ROOT / "docs" / "results" / "benchmark_check.csv"
        with check_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["frame_id", "status", "rot_deg", "rot_raw_deg", "trans_mm", "reproj_px"])
            writer.writeheader()
            for item in checks:
                writer.writerow({k: item.get(k, "") for k in writer.fieldnames})
        print("sanity check:", json.dumps(checks, ensure_ascii=False))


if __name__ == "__main__":
    main()
