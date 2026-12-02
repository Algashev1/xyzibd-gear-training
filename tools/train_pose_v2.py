"""Improved pose training for the synthetic gear dataset (standard keypoint loss).

Adds: higher input resolution, mild geometric augmentation, optional larger backbone.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import torch
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def device_for(requested):
    if requested is None or requested == "auto":
        return "0" if torch.cuda.is_available() else "cpu"
    if requested != "cpu" and requested.isdecimal() and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; choose --device cpu")
    return requested


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "datasets/gear_hr")
    parser.add_argument("--out", type=Path, default=ROOT / "runs_hr")
    parser.add_argument("--name", default="fit")
    parser.add_argument("--model", default="yolo11n-pose.pt")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--imgsz", type=int, default=256)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--degrees", type=float, default=10.0)
    parser.add_argument("--scale", type=float, default=0.25)
    parser.add_argument("--translate", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--resume", type=Path, help="continue an interrupted run from its last.pt")
    args = parser.parse_args()

    torch.set_num_threads(6)
    cv2.setNumThreads(1)
    if args.resume:
        model = YOLO(str(args.resume))
        if model.task != "pose":
            raise ValueError(f"The checkpoint task is {model.task}, expected pose")
        print(f"Resuming pose from {args.resume}", flush=True)
        model.train(resume=str(args.resume), device=device_for(args.device), workers=args.workers)
        print(f"run: {model.trainer.save_dir}", flush=True)
        return

    config_path = args.data / "pose" / "data.yaml"
    if not config_path.is_file():
        config_path = args.data / "data.yaml"
    configuration = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if configuration.get("kpt_shape") != [16, 3]:
        raise ValueError("The pose configuration must have kpt_shape: [16, 3]")
    weights = ROOT / "downloads" / args.model
    model = YOLO(str(weights if weights.exists() else args.model))
    if model.task != "pose":
        raise ValueError(f"The checkpoint task is {model.task}, expected pose")

    torch.set_num_threads(6)
    cv2.setNumThreads(1)
    print(f"Training pose on {device_for(args.device)} imgsz={args.imgsz} batch={args.batch}", flush=True)
    start = time.perf_counter()
    model.train(data=str(config_path), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                workers=args.workers, device=device_for(args.device),
                amp=args.amp and args.device != "cpu", seed=args.seed, plots=False,
                lr0=args.lr0, patience=args.patience,
                project=str(args.out / "pose"), name=args.name, exist_ok=False,
                fliplr=0., flipud=0., hsv_h=0., hsv_s=0., mosaic=0., mixup=0.,
                scale=args.scale, translate=args.translate, degrees=args.degrees)
    print(f"run: {model.trainer.save_dir} elapsed {time.perf_counter() - start:.1f}s", flush=True)
    summary = dict(weights=str(model.trainer.best), save_dir=str(model.trainer.save_dir),
                   args={key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items() if key != "data"})
    (Path(model.trainer.save_dir) / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()





