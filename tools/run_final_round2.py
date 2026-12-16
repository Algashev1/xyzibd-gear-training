"""Final round-2 evaluation: wait for the 320 px flange model, stage the mixed cascade and evaluate on real KP5."""
import csv
import json
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "Scripts" / "python.exe"
MARKER = ROOT / "work/models_320/obj_000004_y11s_best.pt"
LOGS = ROOT / "work/logs"


def run(name, args):
    print(f"START {name} {time.strftime('%H:%M:%S')}", flush=True)
    with (LOGS / f"{name}.log").open("w", encoding="utf-8") as log:
        code = subprocess.run([str(PY), "-u", *args], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
    print(f"END {name} code={code} {time.strftime('%H:%M:%S')}", flush=True)
    return code


while not MARKER.is_file():
    print(f"waiting for {MARKER.name} {time.strftime('%H:%M:%S')}", flush=True)
    time.sleep(120)

final = ROOT / "work/models_final"
(final / "kp5").mkdir(parents=True, exist_ok=True)
shutil.copy2(ROOT / "work/models_detect/detect_yolo11s_parts15_realmix.pt",
             final / "detect_yolo11s_parts15_v2_best.pt")
shutil.copy2(ROOT / "work/models_11m/obj_000002_y11s_best.pt", final / "kp5/obj_000002_y11s_best.pt")
shutil.copy2(MARKER, final / "kp5/obj_000004_y11s_best.pt")
for part in ("obj_000008", "obj_000016", "obj_000017"):
    shutil.copy2(ROOT / f"work/models_kp5_v5_40/{part}_y11s_best.pt", final / "kp5" / f"{part}_y11s_best.pt")

run("flange320_test", ["tools/eval_run.py", "--weights", str(MARKER),
                       "--data", "work/crops/kp5/obj_000004/data.yaml", "--split", "test",
                       "--imgsz", "320", "--device", "0", "--out", "work/eval/pose_v5",
                       "--name", "obj_000004_320"])
run("kp5_real_final", ["tools/kp5_real_improved.py", "--val", "work/xyzibd_val/val",
                       "--models-zip", "downloads/xyzibd/xyzibd_models.zip",
                       "--keypoints", ".tmp/assets/xyzibd-kp5-v1__xyzibd-kp5-v1-metadata/xyzibd_kp5/keypoints.json",
                       "--weights", "work/models_final", "--det-imgsz", "640",
                       "--conf-map", "16=0.05,17=0.05",
                       "--depth-weights", "work/runs/depth/fixed_gv3/best.pt",
                       "work/runs/depth/ens_lr7/best.pt", "work/runs/depth/ens_lr15/best.pt",
                       "--fuse", "znet", "--frames-from", "docs/kp5_real_manifest.json",
                       "--out", "work/eval/kp5_real_final", "--device", "0", "--threads", "6"])

summary = {}
for path in (ROOT / "work/eval/pose_v5").glob("*_test.json"):
    summary[path.stem] = json.loads(path.read_text(encoding="utf-8"))["results"]
for extra in ("obj_000002_11m.json", "obj_000004_320.json"):
    path = ROOT / "work/eval/pose_v5" / extra
    if path.is_file():
        summary[path.stem] = json.loads(path.read_text(encoding="utf-8"))["results"]
real = ROOT / "work/eval/kp5_real_final/summary.json"
table = ROOT / "work/eval/table3_v5_11m/table3_v5_11m.log"
out = dict(pose_test=summary,
           kp5_real=json.loads(real.read_text()) if real.is_file() else None,
           table3=list(csv.DictReader(open(ROOT / "work/eval/table3_v5_11m/table3_reproduced.csv")))
           if (ROOT / "work/eval/table3_v5_11m/table3_reproduced.csv").is_file() else None)
(ROOT / "work/eval/round2_metrics.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print("ROUND2 EVALS DONE", flush=True)
