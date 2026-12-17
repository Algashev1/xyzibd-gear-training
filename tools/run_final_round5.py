"""Round-5 evaluation: new 14-point eye-bolt model on top of the round-3 cascade."""
import json
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "Scripts" / "python.exe"
MARKER = ROOT / "work/models_kp5_new/obj_000008_y11s_best.pt"
LOGS = ROOT / "work/logs"


def run(name, args):
    print(f"START {name} {time.strftime('%H:%M:%S')}", flush=True)
    with (LOGS / f"{name}.log").open("w", encoding="utf-8") as log:
        code = subprocess.run([str(PY), "-u", *args], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
    print(f"END {name} code={code} {time.strftime('%H:%M:%S')}", flush=True)
    return code


while not MARKER.is_file():
    print(f"waiting for new eye model {time.strftime('%H:%M:%S')}", flush=True)
    time.sleep(120)

run("new_test_obj8", ["tools/eval_run.py", "--weights", str(MARKER),
                      "--data", "work/crops/kp5_v5_new/obj_000008/data.yaml", "--split", "test",
                      "--imgsz", "256", "--device", "0", "--out", "work/eval/pose_new",
                      "--name", "obj_000008"])

new = ROOT / "work/models_new"
(new / "kp5").mkdir(parents=True, exist_ok=True)
shutil.copy2(ROOT / "work/models_detect/detect_yolo11s_parts15_realmix.pt",
             new / "detect_yolo11s_parts15_v2_best.pt")
shutil.copy2(ROOT / "work/models_11m/obj_000002_y11s_best.pt", new / "kp5/obj_000002_y11s_best.pt")
shutil.copy2(ROOT / "work/models_320/obj_000004_y11s_best.pt", new / "kp5/obj_000004_y11s_best.pt")
shutil.copy2(ROOT / "work/models_kp5_v5_40/obj_000016_y11s_best.pt", new / "kp5/obj_000016_y11s_best.pt")
shutil.copy2(ROOT / "work/models_kp5_v5_40/obj_000017_y11s_best.pt", new / "kp5/obj_000017_y11s_best.pt")
shutil.copy2(MARKER, new / "kp5/obj_000008_y11s_best.pt")

run("kp5_real_new", [
    "tools/kp5_real_improved.py", "--val", "work/xyzibd_val/val",
    "--models-zip", "downloads/xyzibd/xyzibd_models.zip",
    "--keypoints", "work/keypoints_final.json",
    "--weights", "work/models_new", "--det-imgsz", "640",
    "--det-imgsz-map", "2=960,4=960,16=960,17=960",
    "--conf-map", "16=0.05,17=0.05",
    "--kp-imgsz-map", "4=320", "--kp-conf-map", "17=0.5",
    "--depth-weights", "work/runs/depth/fixed_gv3/best.pt",
    "work/runs/depth/ens_lr7/best.pt", "work/runs/depth/ens_lr15/best.pt",
    "--fuse", "znet", "--frames-from", "docs/kp5_real_manifest.json",
    "--out", "work/eval/kp5_real_new", "--device", "0", "--threads", "6"])

path = ROOT / "work/eval/pose_new/obj_000008.json"
out = dict(pose_test=json.loads(path.read_text(encoding="utf-8"))["results"] if path.is_file() else None,
           kp5_real=json.loads((ROOT / "work/eval/kp5_real_new/summary.json").read_text())
           if (ROOT / "work/eval/kp5_real_new/summary.json").is_file() else None)
(ROOT / "work/eval/round5_metrics.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print("ROUND5 EVALS DONE", flush=True)
