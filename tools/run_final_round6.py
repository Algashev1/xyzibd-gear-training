"""Round-6 evaluation: 11m-pose for eye bolt and ball stud on top of the round-3 cascade."""
import json
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "Scripts" / "python.exe"
MARKER = ROOT / "work/models_11m/obj_000016_y11s_best.pt"
LOGS = ROOT / "work/logs"


def run(name, args):
    print(f"START {name} {time.strftime('%H:%M:%S')}", flush=True)
    with (LOGS / f"{name}.log").open("w", encoding="utf-8") as log:
        code = subprocess.run([str(PY), "-u", *args], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
    print(f"END {name} code={code} {time.strftime('%H:%M:%S')}", flush=True)
    return code


while not MARKER.is_file():
    print(f"waiting for 11m eye/ball models {time.strftime('%H:%M:%S')}", flush=True)
    time.sleep(120)

for part in ("obj_000008", "obj_000016"):
    run(f"test_{part}_11m", ["tools/eval_run.py",
                             "--weights", f"work/models_11m/{part}_y11s_best.pt",
                             "--data", f"work/crops/kp5_v5/{part}/data.yaml", "--split", "test",
                             "--imgsz", "256", "--device", "0", "--out", "work/eval/pose_v5",
                             "--name", f"{part}_11m"])

final = ROOT / "work/models_final6"
(final / "kp5").mkdir(parents=True, exist_ok=True)
shutil.copy2(ROOT / "work/models_detect/detect_yolo11s_parts15_realmix.pt",
             final / "detect_yolo11s_parts15_v2_best.pt")
shutil.copy2(ROOT / "work/models_11m/obj_000002_y11s_best.pt", final / "kp5/obj_000002_y11s_best.pt")
shutil.copy2(ROOT / "work/models_320/obj_000004_y11s_best.pt", final / "kp5/obj_000004_y11s_best.pt")
shutil.copy2(ROOT / "work/models_kp5_v5_40/obj_000017_y11s_best.pt", final / "kp5/obj_000017_y11s_best.pt")
for part in ("obj_000008", "obj_000016"):
    shutil.copy2(ROOT / f"work/models_11m/{part}_y11s_best.pt", final / "kp5" / f"{part}_y11s_best.pt")

run("kp5_real_final6", [
    "tools/kp5_real_improved.py", "--val", "work/xyzibd_val/val",
    "--models-zip", "downloads/xyzibd/xyzibd_models.zip",
    "--keypoints", ".tmp/assets/xyzibd-kp5-v1__xyzibd-kp5-v1-metadata/xyzibd_kp5/keypoints.json",
    "--weights", "work/models_final6", "--det-imgsz", "640",
    "--det-imgsz-map", "2=960,4=960,16=960,17=960",
    "--conf-map", "16=0.05,17=0.05",
    "--kp-imgsz-map", "4=320", "--kp-conf-map", "17=0.5",
    "--depth-weights", "work/runs/depth/fixed_gv3/best.pt",
    "work/runs/depth/ens_lr7/best.pt", "work/runs/depth/ens_lr15/best.pt",
    "--fuse", "znet", "--frames-from", "docs/kp5_real_manifest.json",
    "--out", "work/eval/kp5_real_final6", "--device", "0", "--threads", "6"])

metrics = {}
for part in ("obj_000008", "obj_000016"):
    path = ROOT / f"work/eval/pose_v5/{part}_11m.json"
    if path.is_file():
        metrics[part] = json.loads(path.read_text(encoding="utf-8"))["results"]
out = dict(pose_test=metrics,
           kp5_real=json.loads((ROOT / "work/eval/kp5_real_final6/summary.json").read_text())
           if (ROOT / "work/eval/kp5_real_final6/summary.json").is_file() else None)
(ROOT / "work/eval/round6_metrics.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print("ROUND6 EVALS DONE", flush=True)
