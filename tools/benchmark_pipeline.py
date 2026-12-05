"""Prepare 640x640 frames and benchmark the two-stage pose pipeline."""
import argparse
import json
import random
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA_ZIP = ROOT / "pose-pilot-src" / "xyzibd-gear-dataset-v1.zip"
LABEL = "obj_000002"


def resize640(image):
    h, w = image.shape[:2]
    scale = 640 / max(h, w)
    small = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))))
    out = np.full((640, 640, 3), 114, np.uint8)
    y, x = (640 - small.shape[0]) // 2, (640 - small.shape[1]) // 2
    out[y:y + small.shape[0], x:x + small.shape[1]] = small
    return out


def prepare(out_dir, count, seed=20261205):
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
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
            cv2.imwrite(str(out_dir / f"frame_{made:04d}.png"), resize640(crop))
            made += 1
    print("prepared", made, "frames in", out_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--frames", type=Path, default=ROOT / ".tmp" / "bench_frames")
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--detector", type=Path, default=ROOT / "models" / "detect_yolo11s_parts15_v2_best.pt")
    parser.add_argument("--pose", type=Path, default=ROOT / "models" / "pose_yolo11m_v3scratch_best.pt")
    parser.add_argument("--classes", nargs="+", type=int, default=[1, 5, 15])
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "results" / "latency_frames.csv")
    parser.add_argument("--summary", type=Path, default=ROOT / "docs" / "results" / "latency_summary.csv")
    args = parser.parse_args()

    if args.prepare:
        prepare(args.frames, args.count)
        return

    from ultralytics import YOLO

    torch.backends.cudnn.benchmark = True
    frames = sorted(args.frames.glob("*.png"))[: args.count]
    if not frames:
        raise SystemExit("no frames; run with --prepare first")
    detector = YOLO(str(args.detector))
    pose_model = YOLO(str(args.pose))
    label_index = next(int(k) for k, v in detector.names.items() if v == LABEL)

    rows = []
    for class_count in args.classes:
        allowed = set(range(min(class_count, len(detector.names)))) | {label_index}
        for frame in frames[: args.warmup]:
            image = cv2.imread(str(frame))
            detector.predict(image, imgsz=640, conf=0.25, verbose=False)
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
            poses = 0
            for box in boxes:
                x1, y1, x2, y2 = [int(v) for v in box]
                crop = image[max(0, y1):y2, max(0, x1):x2]
                if crop.size == 0:
                    continue
                pose_model.predict(crop, imgsz=256, conf=0.25, verbose=False)
                poses += 1
            torch.cuda.synchronize()
            latency = (time.perf_counter() - start) * 1000
            status = "issued" if poses else ("pose_failed" if boxes else "no_detection")
            rows.append({"frame_id": frame.stem, "classes": class_count, "latency_ms": round(latency, 3),
                         "detections": len(boxes), "poses": poses, "status": status,
                         "discard": index < 20})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv_writer = __import__("csv").DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = []
    for class_count in args.classes:
        subset = [r for r in rows if r["classes"] == class_count and not r.get("discard")]
        lat = np.array([r["latency_ms"] for r in subset])
        total = lat.sum() / 1000
        instances = sum(r["detections"] for r in subset)
        solved = sum(r["poses"] for r in subset)
        frames_with_pose = sum(1 for r in subset if r["poses"] > 0)
        summary.append({"classes": class_count, "frames": len(subset),
                        "throughput_fps": round(len(subset) / total, 1),
                        "median_ms": round(float(np.median(lat)), 2),
                        "p95_ms": round(float(np.percentile(lat, 95)), 2),
                        "share_le_40ms": round(float((lat <= 40).mean()) * 100, 1),
                        "frames_with_pose": frames_with_pose,
                        "frames_with_pose_pct": round(frames_with_pose / len(subset) * 100, 1),
                        "instances": instances, "solved_instances": solved,
                        "solved_instance_pct": round(solved / instances * 100, 1) if instances else 0.0})
    with args.summary.open("w", newline="", encoding="utf-8") as handle:
        writer = __import__("csv").DictWriter(handle, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
