"""Run the depth control experiments (no scene-10 link) and stage their artifacts."""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "datasets_parts" / "xyzibd-gear-depth-v4" / "downloads"
TRAIN = RELEASE / "train_depth_v4.py"
CROPS = RELEASE / "make_depth_crops.py"
GEAR_V3 = ROOT / "datasets_parts" / "xyzibd-gear-v3" / "xyzibd_gear_v3"
ERRORS = ROOT / "depth_control" / "box_errors_other_scenes.json"
ENV = {**os.environ, "PYTHONUTF8": "1", "OMP_NUM_THREADS": "2",
       "TORCH_HOME": str(ROOT / ".tmp" / "torch")}


def run(name, command):
    print(f"{name}: {' '.join(str(part) for part in command)}", flush=True)
    start = time.perf_counter()
    log = ROOT / ".tmp" / "logs" / f"depth_control_{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as handle:
        code = subprocess.run([str(part) for part in command], stdout=handle, stderr=subprocess.STDOUT, env=ENV).returncode
    print(f"{name}: exit {code}, {(time.perf_counter() - start) / 60:.1f} min", flush=True)
    return code == 0


def stage(run_name, out_dir):
    best = Path(out_dir) / "best.pt"
    if best.is_file():
        shutil.copy2(best, ROOT / "models" / f"depth_v4_{run_name}.pt")
    log = Path(out_dir) / "log.json"
    if log.is_file():
        shutil.copy2(log, ROOT / "docs" / "results" / f"depth_control_{run_name}.json")
    print(f"staged {run_name}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", default=["fixed_gv3_det", "fixed_gv3_other"])
    args = parser.parse_args()

    if "fixed_gv3_det" in args.runs:
        out = ROOT / "runs_depth_control" / "fixed_gv3_det"
        run("fixed_gv3_det", [sys.executable, TRAIN, "--data", ROOT / "xyzibd_gear_depth_v4",
                              "--out", out, "--mode", "fixed", "--sources", "gv3", "--variants", "det",
                              "--epochs", "15", "--lr", "1e-3", "--batch", "128", "--workers", "8", "--resume"])
        stage("fixed_gv3_det", out)

    if "fixed_gv3_other" in args.runs:
        data_other = ROOT / "xyzibd_gear_depth_v4_other"
        if not (data_other / "depth" / "train.csv").is_file():
            run("crops_other", [sys.executable, CROPS, "--out", data_other, "--gear-v3", GEAR_V3,
                                "--det", RELEASE, "--errors", ERRORS])
        out = ROOT / "runs_depth_control" / "fixed_gv3_other"
        run("fixed_gv3_other", [sys.executable, TRAIN, "--data", data_other,
                                "--out", out, "--mode", "fixed", "--sources", "gv3", "--variants", "det,jit",
                                "--epochs", "15", "--lr", "1e-3", "--batch", "128", "--workers", "8", "--resume"])
        stage("fixed_gv3_other", out)
    print("depth control finished", flush=True)


if __name__ == "__main__":
    main()
