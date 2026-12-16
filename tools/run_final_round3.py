"""Final round-3 evaluation: wait for the 320 px eye-bolt model, stage the mixed cascade and evaluate on real KP5."""
import json
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "Scripts" / "python.exe"
MARKER = ROOT / "work/models_320/obj_000008_y11s_best.pt"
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

final = ROOT / "work/models_final3"
(final / "kp5").mkdir(parents=True, exist_ok=True)
shutil.copy2(ROOT / "work/models_detect/detect_yolo11s_parts15_realmix.pt",
             final / "detect_yolo11s_parts15_v2_best.pt")
shutil.copy2(ROOT / "work/models_11m/obj_000002_y11s_best.pt", final / "kp5/obj_000002_y11s_best.pt")
shutil.copy2(ROOT / "work/models_320/obj_000004_y11s_best.pt", final / "kp5/obj_000004_y11s_best.pt")
shutil.copy2(MARKER, final / "kp5/obj_000008_y11s_best.pt")
shutil.copy2(ROOT / "work/models_kp5_v5_40/obj_000016_y11s_best.pt", final / "kp5/obj_000016_y11s_best.pt")
shutil.copy2(ROOT / "work/models_kp5_v5_40/obj_000017_y11s_best.pt", final / "kp5/obj_000017_y11s_best.pt")

run("eye320_test", ["tools/eval_run.py", "--weights", str(MARKER),
                    "--data", "work/crops/kp5/obj_000008/data.yaml", "--split", "test",
                    "--imgsz", "320", "--device", "0", "--out", "work/eval/pose_v5",
                    "--name", "obj_000008_320"])
run("kp5_real_final3", [
    "tools/kp5_real_improved.py", "--val", "work/xyzibd_val/val",
    "--models-zip", "downloads/xyzibd/xyzibd_models.zip",
    "--keypoints", ".tmp/assets/xyzibd-kp5-v1__xyzibd-kp5-v1-metadata/xyzibd_kp5/keypoints.json",
    "--weights", "work/models_final3", "--det-imgsz", "640",
    "--det-imgsz-map", "2=960,4=960,16=960,17=960",
    "--conf-map", "16=0.05,17=0.05",
    "--kp-imgsz-map", "4=320,8=320", "--kp-conf-map", "17=0.5",
    "--depth-weights", "work/runs/depth/fixed_gv3/best.pt",
    "work/runs/depth/ens_lr7/best.pt", "work/runs/depth/ens_lr15/best.pt",
    "--fuse", "znet", "--frames-from", "docs/kp5_real_manifest.json",
    "--out", "work/eval/kp5_real_final3", "--device", "0", "--threads", "6"])

metrics = {}
for path in (ROOT / "work/eval/pose_v5").glob("*_test.json"):
    metrics[path.stem] = json.loads(path.read_text(encoding="utf-8"))["results"]
for extra in ("obj_000008_320.json",):
    path = ROOT / "work/eval/pose_v5" / extra
    if path.is_file():
        metrics[path.stem] = json.loads(path.read_text(encoding="utf-8"))["results"]
out = dict(pose_test=metrics,
           kp5_real=json.loads((ROOT / "work/eval/kp5_real_final3/summary.json").read_text())
           if (ROOT / "work/eval/kp5_real_final3/summary.json").is_file() else None)
(ROOT / "work/eval/round3_metrics.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print("ROUND3 EVALS DONE", flush=True)
