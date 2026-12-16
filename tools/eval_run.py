"""Evaluate a trained YOLO detect/pose checkpoint on a chosen split and dump metrics as JSON."""
import argparse
import json
import time
from pathlib import Path

import torch
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", default="val")
    a = ap.parse_args()
    torch.set_num_threads(6)
    model = YOLO(str(a.weights.resolve(strict=True)))
    start = time.perf_counter()
    metrics = model.val(data=str(a.data.resolve()), split=a.split, imgsz=a.imgsz,
                        device=a.device, workers=0, plots=False, project=str(a.out.resolve()),
                        name=a.name, exist_ok=True)
    result = dict(weights=str(a.weights), data=str(a.data), split=a.split, imgsz=a.imgsz,
                  seconds=round(time.perf_counter() - start, 1),
                  results=metrics.results_dict)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"{a.name}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()
