"""Training chain: wait for the gear pose model, then train detector, depth refiner and the other four pose models."""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "Scripts" / "python.exe"
LOGS = ROOT / "work" / "logs"
LOGS.mkdir(parents=True, exist_ok=True)


def run(name, args):
    print(f"START {name} {time.strftime('%H:%M:%S')}", flush=True)
    with (LOGS / f"{name}.log").open("w", encoding="utf-8") as log:
        code = subprocess.run([str(PY), "-u", *args], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
    print(f"END {name} code={code} {time.strftime('%H:%M:%S')}", flush=True)
    return code


marker = ROOT / "work" / "models_kp5" / "obj_000002_y11s_best.pt"
while not marker.is_file():
    print(f"waiting for {marker.name} {time.strftime('%H:%M:%S')}", flush=True)
    time.sleep(30)

run("detect", ["tools/train_detector_run.py", "--data", "work/datasets/xyzibd_parts_v2/detect/data.yaml",
               "--epochs", "40", "--imgsz", "512", "--batch", "32", "--workers", "8", "--device", "0"])
run("depth", ["downloads/xyzibd-gear-depth-v4__train_depth_v4.py", "--data", "work/depth/v4",
              "--out", "work/runs/depth/fixed_gv3", "--mode", "fixed", "--size", "224",
              "--epochs", "12", "--batch", "128", "--workers", "8", "--device", "cuda"])
run("pose_rest", ["tools/train_kp5_run.py", "--crops", "work/crops/kp5", "--runs", "work/runs/kp5",
                  "--models", "work/models_kp5", "--epochs", "24", "--batch", "96", "--workers", "8",
                  "--device", "0", "--skip-done", "--parts", "obj_000004", "obj_000008", "obj_000016", "obj_000017"])
print("CHAIN DONE", flush=True)
