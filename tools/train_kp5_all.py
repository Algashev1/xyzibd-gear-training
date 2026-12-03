"""Train the five KP5 pose models sequentially and stage the weights for the repository."""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
YOLO = ROOT / ".venv" / "Scripts" / "yolo.exe"
PARTS = ("obj_000002", "obj_000004", "obj_000008", "obj_000016", "obj_000017")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--crops", type=Path, default=ROOT / "kp5_crops")
    parser.add_argument("--model", default="yolo11s-pose.pt")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--parts", nargs="+", default=list(PARTS))
    parser.add_argument("--skip-done", action="store_true")
    args = parser.parse_args()

    models_dir = ROOT / "models" / "kp5"
    results_dir = ROOT / "docs" / "results"
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    log_dir = ROOT / ".tmp" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    for part in args.parts:
        data = args.crops / part / "data.yaml"
        if not data.is_file():
            print(f"{part}: missing {data}", flush=True)
            continue
        run_dir = ROOT / "runs" / "kp5" / f"{part}_y11s"
        best = run_dir / "weights" / "best.pt"
        if args.skip_done and best.is_file():
            print(f"{part}: already trained, staging", flush=True)
        else:
            command = [
                str(YOLO), "pose", "train",
                f"model={args.model}", f"data={data}", "imgsz=256",
                f"epochs={args.epochs}", f"batch={args.batch}", "device=0",
                f"workers={args.workers}", f"project={ROOT / 'runs' / 'kp5'}",
                f"name={part}_y11s", "exist_ok=True", "fliplr=0", "flipud=0",
                "hsv_h=0", "hsv_s=0", "mosaic=0", "mixup=0", "scale=0.25",
                "translate=0.08", "degrees=10", f"patience={args.patience}",
            ]
            print(f"{part}: {' '.join(command)}", flush=True)
            start = time.perf_counter()
            with (log_dir / f"kp5_{part}.log").open("w", encoding="utf-8") as log:
                completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
            print(f"{part}: exit {completed.returncode}, {time.perf_counter() - start:.0f}s", flush=True)
            if completed.returncode != 0:
                continue
        if best.is_file():
            shutil.copy2(best, models_dir / f"{part}_y11s_best.pt")
        results = run_dir / "results.csv"
        if results.is_file():
            shutil.copy2(results, results_dir / f"kp5_{part}_results.csv")
        print(f"{part}: staged {best}", flush=True)
    print("all requested parts finished", flush=True)


if __name__ == "__main__":
    sys.exit(main())
