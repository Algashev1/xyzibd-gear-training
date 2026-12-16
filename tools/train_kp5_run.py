"""Train one YOLO11s-pose model per KP5 part, sequentially, and stage best weights.

Same recipe as the xyzibd-kp5-v1 release (TRAINING.md): imgsz 256, 40 epochs by default,
fliplr/flipud off, photometric aug off, scale 0.25 / translate 0.08 / degrees 10, patience 10.
Paths are configurable; weights are staged to --models instead of the repository models/ dir.
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import torch
from ultralytics import YOLO

PARTS = ("obj_000002", "obj_000004", "obj_000008", "obj_000016", "obj_000017")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--crops", type=Path, default=Path("work/crops/kp5"))
    ap.add_argument("--runs", type=Path, default=Path("work/runs/kp5"))
    ap.add_argument("--models", type=Path, default=Path("work/models_kp5"))
    ap.add_argument("--init", default="yolo11s-pose.pt")
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--batch", type=int, default=96)
    ap.add_argument("--imgsz", type=int, default=256)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--parts", nargs="+", default=list(PARTS))
    ap.add_argument("--skip-done", action="store_true")
    a = ap.parse_args()

    a.models.mkdir(parents=True, exist_ok=True)
    a.runs.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)
    summary = []
    for part in a.parts:
        data = (a.crops / part / "data.yaml").resolve()
        if not data.is_file():
            print(f"{part}: missing {data}", flush=True)
            continue
        run_name = f"{part}_y11s"
        run_dir = a.runs / run_name
        best = run_dir / "weights" / "best.pt"
        last = run_dir / "weights" / "last.pt"
        results = run_dir / "results.csv"
        done_epochs = 0
        if results.is_file():
            done_epochs = max(0, len(results.read_text(encoding="utf-8").strip().splitlines()) - 1)
        if a.skip_done and best.is_file() and done_epochs >= a.epochs:
            print(f"{part}: already trained ({done_epochs} epochs), staging", flush=True)
        elif last.is_file() and done_epochs < a.epochs:
            print(f"{part}: resuming from epoch {done_epochs} -> {a.epochs}", flush=True)
            model = YOLO(str(last))
            start = time.perf_counter()
            model.train(resume=str(last), device=a.device, workers=a.workers)
            print(f"{part}: {time.perf_counter() - start:.0f}s -> {run_dir}", flush=True)
        else:
            model = YOLO(a.init)
            start = time.perf_counter()
            model.train(data=str(data), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
                        device=a.device, workers=a.workers, patience=a.patience,
                        project=str(a.runs.resolve()), name=run_name, exist_ok=True,
                        fliplr=0., flipud=0., hsv_h=0., hsv_s=0., mosaic=0., mixup=0.,
                        scale=.25, translate=.08, degrees=10., amp=True, plots=False,
                        seed=17)
            print(f"{part}: {time.perf_counter() - start:.0f}s -> {run_dir}", flush=True)
        if best.is_file():
            shutil.copy2(best, a.models / f"{part}_y11s_best.pt")
        if results.is_file():
            shutil.copy2(results, a.models / f"{part}_results.csv")
        summary.append(dict(part=part, best=str(best), exists=best.is_file(), epochs=done_epochs))
    (a.models / "training_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("all requested parts finished", flush=True)


if __name__ == "__main__":
    main()
