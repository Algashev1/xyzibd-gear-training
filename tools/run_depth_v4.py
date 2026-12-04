"""Run the three depth-v4 experiments sequentially and stage weights/logs for the repository."""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "datasets_parts" / "xyzibd-gear-depth-v4" / "downloads"
SCRIPT = RELEASE / "train_depth_v4.py"
CONFIGS = {
    "box_gv3": ["--mode", "box", "--sources", "gv3", "--init", str(ROOT / "models" / "depth_resnet18_v3_best.pt"),
                "--epochs", "4", "--lr", "3e-4"],
    "fixed_gv3": ["--mode", "fixed", "--sources", "gv3", "--epochs", "15", "--lr", "1e-3"],
    "fixed_all": ["--mode", "fixed", "--sources", "gv3,pv2,kp5", "--epochs", "15", "--lr", "1e-3"],
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "xyzibd_gear_depth_v4")
    parser.add_argument("--runs", nargs="+", default=["box_gv3", "fixed_gv3", "fixed_all"])
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    models = ROOT / "models"
    results = ROOT / "docs" / "results"
    logs = ROOT / ".tmp" / "logs"
    models.mkdir(exist_ok=True)
    results.mkdir(exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    for run in args.runs:
        out = ROOT / "runs_depth_v4" / run
        command = [sys.executable, str(SCRIPT), "--data", str(args.data), "--out", str(out),
                   "--batch", str(args.batch), "--workers", str(args.workers), "--resume", *CONFIGS[run]]
        print(f"{run}: {' '.join(command)}", flush=True)
        start = time.perf_counter()
        with (logs / f"depth_v4_{run}.log").open("w", encoding="utf-8") as log:
            completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                       env={**__import__("os").environ, "TORCH_HOME": str(ROOT / ".tmp" / "torch")})
        print(f"{run}: exit {completed.returncode}, {time.perf_counter() - start:.0f}s", flush=True)
        if (out / "best.pt").is_file():
            shutil.copy2(out / "best.pt", models / f"depth_v4_{run}.pt")
        if (out / "log.json").is_file():
            shutil.copy2(out / "log.json", results / f"depth_v4_{run}.json")
    print("depth v4 runs finished", flush=True)


if __name__ == "__main__":
    main()
