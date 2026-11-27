"""Train YOLO11n detection or YOLO11n-pose on the gear dataset."""
import argparse
import time
from pathlib import Path

import cv2
import torch
import yaml
from ultralytics import YOLO

from gear_training.assets import ROOT, ensure_asset
from gear_training.cyclic_loss import configure_cyclic_loss

SETTINGS = {"detect": (40, 512, "yolo11n.pt"), "pose": (60, 192, "yolo11n-pose.pt")}
DEFAULT_DATASET = ROOT / "datasets/gear"
DEFAULT_RUNS = ROOT / "runs"


def device_for(requested):
    if requested is None or requested == "auto":
        return "0" if torch.cuda.is_available() else "cpu"
    if requested != "cpu" and requested.isdecimal() and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Install the GPU build of PyTorch or choose --device cpu.")
    return requested


def dataset_config(dataset, task):
    path = dataset.resolve() / task / "data.yaml"
    configuration = yaml.safe_load(path.read_text(encoding="utf-8"))
    if task == "pose" and configuration.get("kpt_shape") != [16, 3]:
        raise ValueError("The pose configuration must have kpt_shape: [16, 3]")
    return path


def train(args):
    checkpoint = args.resume or args.weights
    epochs, image_size, initial_weights = SETTINGS[args.task]
    if checkpoint is None:
        checkpoint = ensure_asset(initial_weights)
    device = device_for(args.device)
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    model = YOLO(str(checkpoint.resolve(strict=True)))
    if model.task != args.task:
        raise ValueError(f"The checkpoint task is {model.task}, expected {args.task}")
    if args.task == "pose":
        model.add_callback("on_train_start", configure_cyclic_loss)

    print(f"Training {args.task} on {device}", flush=True)
    start = time.perf_counter()
    if args.resume:
        model.train(resume=str(checkpoint.resolve()), device=device, workers=args.workers)
    else:
        model.train(data=str(dataset_config(args.dataset, args.task)), epochs=args.epochs or epochs,
                    imgsz=args.imgsz or image_size, batch=args.batch, workers=args.workers,
                    device=device, amp=args.amp and device != "cpu", seed=args.seed, plots=False,
                    project=str(args.out.resolve() / args.task), name=args.name,
                    exist_ok=False, fliplr=0., flipud=0., hsv_h=0., hsv_s=0., mosaic=0.,
                    mixup=0., scale=.13, translate=.05)
    print(f"Checkpoint: {model.trainer.last.name}; run: {model.trainer.save_dir.name}; "
          f"elapsed {time.perf_counter() - start:.1f}s", flush=True)
    return model.trainer.save_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=tuple(SETTINGS))
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--out", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("--name", default="fit")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--weights", type=Path, help="Initialize a new run from these weights")
    mode.add_argument("--resume", type=Path, help="Resume an interrupted run from its last.pt")
    parser.add_argument("--device", default="auto", help="auto, cpu, or one GPU index such as 0")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--amp", action="store_true", help="Enable mixed precision on a supported GPU")
    args = parser.parse_args()
    chosen = [args.batch, args.threads, args.epochs or 1, args.imgsz or 1]
    if min(chosen) < 1 or args.workers < 0 or args.epochs == 0 or args.imgsz == 0:
        parser.error("Batch, threads, image size and epochs must be positive; workers may be zero")
    if args.resume and (args.epochs is not None or args.imgsz is not None or args.amp):
        parser.error("Resuming restores the training settings saved in the checkpoint")
    try:
        train(args)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
