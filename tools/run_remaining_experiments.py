"""Run the remaining comparison experiments from the release instructions and stage their artifacts."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "Scripts" / "python.exe"
YOLO = ROOT / ".venv" / "Scripts" / "yolo.exe"
MODELS = ROOT / "models"
RESULTS = ROOT / "docs" / "results"
LOGS = ROOT / ".tmp" / "logs"
ENV = {**os.environ, "PYTHONUTF8": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
       "TORCH_HOME": str(ROOT / ".tmp" / "torch"),
       "YOLO_CONFIG_DIR": str(ROOT / ".tmp" / "ultralytics"),
       "MPLCONFIGDIR": str(ROOT / ".tmp" / "mpl")}


def run(name, command, log_name):
    print(f"{name}: {' '.join(str(part) for part in command)}", flush=True)
    start = time.perf_counter()
    with (LOGS / f"{log_name}.log").open("w", encoding="utf-8") as log:
        completed = subprocess.run([str(part) for part in command], stdout=log, stderr=subprocess.STDOUT, env=ENV)
    print(f"{name}: exit {completed.returncode}, {(time.perf_counter() - start) / 60:.1f} min", flush=True)
    return completed.returncode == 0


def stage(run_dir, model_name, results_name):
    best = Path(run_dir) / "weights" / "best.pt"
    if best.is_file():
        shutil.copy2(best, MODELS / model_name)
    csv_path = Path(run_dir) / "results.csv"
    if csv_path.is_file():
        shutil.copy2(csv_path, RESULTS / results_name)
    print(f"staged {best} -> models/{model_name}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="+", default=None)
    args = parser.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)

    experiments = []

    experiments.append(("detect_v2_scratch", lambda: (
        run("detect_v2_scratch",
            [PY, ROOT / "tools" / "train_parts_detector.py",
             "--data", ROOT / "datasets_parts" / "xyzibd-parts-v2" / "xyzibd_parts_v2" / "detect" / "data.yaml",
             "--model", "yolo11s.pt", "--epochs", "60", "--imgsz", "512", "--batch", "32", "--workers", "8",
             "--name", "y11s_512_v2", "--lr0", "0.01", "--patience", "15"],
            "exp_detect_v2_scratch"),
        stage(ROOT / "runs" / "parts" / "y11s_512_v2",
              "detect_yolo11s_parts15_v2_scratch.pt", "parts15_v2_detect_scratch.csv"),
    )))

    experiments.append(("depth_v3_30ep", lambda: (
        run("depth_v3_30ep",
            [PY, ROOT / "tools" / "train_depth_resumable.py", "--data", ROOT / "gear_v3_crops",
             "--out", ROOT / "runs" / "gear_v3" / "depth30", "--epochs", "30", "--batch", "128",
             "--workers", "8", "--lr", "1e-3"],
            "exp_depth_v3_30ep"),
        stage(ROOT / "runs" / "gear_v3" / "depth30", "depth_resnet18_v3_30ep_best.pt",
              "depth_v3_30ep_log.json"),
    )))

    experiments.append(("pose_v3jitter_30ep", lambda: (
        run("pose_v3jitter_30ep",
            [PY, ROOT / "tools" / "train_pose_v2.py", "--data", ROOT / "gear_v3_crops",
             "--model", ROOT / "models" / "pose_yolo11m_v3jitter_best.pt", "--epochs", "26",
             "--imgsz", "256", "--batch", "64", "--amp", "--lr0", "3e-4", "--patience", "10",
             "--workers", "8", "--out", ROOT / "runs" / "gear_v3", "--name", "pose_jitter_ft4"],
            "exp_pose_v3jitter_30ep"),
        stage(ROOT / "runs" / "gear_v3" / "pose" / "pose_jitter_ft4",
              "pose_yolo11m_v3jitter_30ep_best.pt", "pose_v3jitter_30ep_results.csv"),
    )))

    experiments.append(("pose_v3_scratch", lambda: (
        run("pose_v3_scratch",
            [PY, ROOT / "tools" / "train_pose_v2.py", "--data", ROOT / "gear_v3_crops",
             "--model", "yolo11m-pose.pt", "--epochs", "60", "--imgsz", "256", "--batch", "64",
             "--amp", "--lr0", "0.01", "--patience", "10", "--workers", "8",
             "--out", ROOT / "runs" / "gear_v3", "--name", "pose_scratch"],
            "exp_pose_v3_scratch"),
        stage(ROOT / "runs" / "gear_v3" / "pose" / "pose_scratch",
              "pose_yolo11m_v3scratch_best.pt", "pose_v3_scratch_results.csv"),
    )))

    for name, action in experiments:
        if args.only and name not in args.only:
            continue
        print(f"===== {name} =====", flush=True)
        try:
            action()
        except Exception as error:  # noqa: BLE001
            print(f"{name}: failed {type(error).__name__}: {error}", flush=True)
    print("experiments finished", flush=True)


if __name__ == "__main__":
    main()
