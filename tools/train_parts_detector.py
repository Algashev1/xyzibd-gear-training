"""Train a 15-class detector on the xyzibd-parts-v1 synthetic dataset (per TRAINING.md)."""
import argparse
import json
import time
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

ROOT = Path(r"C:\Users\Algashev\Documents\GitHub\xyzibd-gear-training")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "datasets_parts" / "xyzibd_parts_v1" / "detect" / "data.yaml")
    parser.add_argument("--model", default="yolo11s.pt")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--project", type=Path, default=ROOT / "runs" / "parts")
    parser.add_argument("--name", default="y11s_512")
    parser.add_argument("--cache", default=None, help="ram, disk or empty")
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--patience", type=int, default=20)
    args = parser.parse_args()

    weights = ROOT / "downloads" / args.model
    model = YOLO(str(weights if weights.exists() else args.model))
    torch.set_num_threads(6)
    cv2.setNumThreads(1)
    start = time.perf_counter()
    model.train(data=str(args.data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                workers=args.workers, device=args.device, amp=True, seed=17,
                project=str(args.project), name=args.name, exist_ok=False,
                patience=args.patience, close_mosaic=10, lr0=args.lr0, fliplr=0.5, flipud=0.5, mosaic=1.0,
                cache=args.cache if args.cache else False, plots=True)
    print(f"run: {model.trainer.save_dir} elapsed {time.perf_counter() - start:.1f}s", flush=True)
    summary = dict(save_dir=str(model.trainer.save_dir), best=str(model.trainer.best),
                   epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, model=args.model)
    (Path(model.trainer.save_dir) / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

