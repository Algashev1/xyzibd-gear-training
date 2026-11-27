"""Run the standard Ultralytics evaluation on the requested dataset split."""
import argparse
from pathlib import Path

import torch
from ultralytics import YOLO

from train import DEFAULT_DATASET, DEFAULT_RUNS, SETTINGS, dataset_config, device_for


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=tuple(SETTINGS))
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--out", type=Path, default=DEFAULT_RUNS / "eval")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    model = YOLO(str(args.weights.resolve(strict=True)))
    if model.task != args.task:
        parser.error(f"The checkpoint task is {model.task}, expected {args.task}")
    model.val(data=str(dataset_config(args.dataset, args.task)), split=args.split,
              imgsz=args.imgsz or SETTINGS[args.task][1], device=device_for(args.device),
              workers=0, plots=False, project=str(args.out.resolve()), name=f"{args.task}_{args.split}")


if __name__ == "__main__":
    main()
