"""Round-9 evaluation: 11m gear pose at 320 px for KP5 and table 3."""
import json
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "Scripts" / "python.exe"
MARKER = ROOT / "work/models_gear_11m/obj_000002_y11s_best.pt"
LOGS = ROOT / "work/logs"


def run(name, args, cwd=ROOT):
    print(f"START {name} {time.strftime('%H:%M:%S')}", flush=True)
    with (LOGS / f"{name}.log").open("w", encoding="utf-8") as log:
        code = subprocess.run([str(PY), "-u", *args], cwd=cwd, stdout=log, stderr=subprocess.STDOUT).returncode
    print(f"END {name} code={code} {time.strftime('%H:%M:%S')}", flush=True)
    return code


while not MARKER.is_file():
    print(f"waiting for 11m gear model {time.strftime('%H:%M:%S')}", flush=True)
    time.sleep(120)

run("test_obj_000002_11m320", ["tools/eval_run.py", "--weights", str(MARKER),
                              "--data", "work/crops/kp5_v5/obj_000002/data.yaml", "--split", "test",
                              "--imgsz", "320", "--device", "0", "--out", "work/eval/pose_v5",
                              "--name", "obj_000002_11m320"])

final = ROOT / "work/models_final9"
(final / "kp5").mkdir(parents=True, exist_ok=True)
shutil.copy2(ROOT / "work/models_final8/detect_yolo11s_parts15_v2_best.pt",
             final / "detect_yolo11s_parts15_v2_best.pt")
shutil.copy2(MARKER, final / "kp5/obj_000002_y11s_best.pt")
shutil.copy2(ROOT / "work/models_final8/kp5/obj_000004_y11s_best.pt", final / "kp5/obj_000004_y11s_best.pt")
shutil.copy2(ROOT / "work/models_final8/kp5/obj_000008_y11s_best.pt", final / "kp5/obj_000008_y11s_best.pt")
shutil.copy2(ROOT / "work/models_final8/kp5/obj_000016_y11s_best.pt", final / "kp5/obj_000016_y11s_best.pt")
shutil.copy2(ROOT / "work/models_final8/kp5/obj_000017_y11s_best.pt", final / "kp5/obj_000017_y11s_best.pt")

run("kp5_real_final9", [
    "tools/kp5_real_improved.py", "--val", "work/xyzibd_val/val",
    "--models-zip", "downloads/xyzibd/xyzibd_models.zip",
    "--keypoints", ".tmp/assets/xyzibd-kp5-v1__xyzibd-kp5-v1-metadata/xyzibd_kp5/keypoints.json",
    "--weights", "work/models_final9", "--det-imgsz", "640",
    "--det-imgsz-map", "2=960,4=960,16=1024,17=960",
    "--conf-map", "16=0.05,17=0.05",
    "--kp-imgsz-map", "2=320,4=320", "--kp-conf-map", "17=0.5",
    "--depth-weights", "work/runs/depth/fixed_gv3/best.pt",
    "work/runs/depth/ens_lr7/best.pt", "work/runs/depth/ens_lr15/best.pt",
    "--fuse", "znet", "--refine-map", "16=1", "--refine-iterations", "2",
    "--frames-from", "docs/kp5_real_manifest.json",
    "--out", "work/eval/kp5_real_final9", "--device", "0", "--threads", "6"])

paper = ROOT / "work/paper_repo_gear"
backup = ROOT / "work/paper_repo_gear/models/kp5/obj_000002_y11s_best.pt"
keep = ROOT / "work/paper_repo_gear/models/kp5/obj_000002_y11s_best_backup.pt"
shutil.copy2(backup, keep)
shutil.copy2(MARKER, backup)
outdir = ROOT / "work/eval/table3_gear11m320"
outdir.mkdir(parents=True, exist_ok=True)
run("table3_gear11m320", ["work/paper_repo_gear/reproduce_table3.py",
                          "--xyzibd", "work/xyzibd_val", "--repo", "work/paper_repo_gear",
                          "--threads", "6"], cwd=outdir)
shutil.copy2(keep, backup)

path = ROOT / "work/eval/pose_v5/obj_000002_11m320.json"
import csv
out = dict(pose_test=json.loads(path.read_text(encoding="utf-8"))["results"] if path.is_file() else None,
           kp5_real=json.loads((ROOT / "work/eval/kp5_real_final9/summary.json").read_text())
           if (ROOT / "work/eval/kp5_real_final9/summary.json").is_file() else None,
           table3=list(csv.DictReader(open(outdir / "table3_reproduced.csv")))
           if (outdir / "table3_reproduced.csv").is_file() else None)
(ROOT / "work/eval/round9_metrics.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print("ROUND9 EVALS DONE", flush=True)
