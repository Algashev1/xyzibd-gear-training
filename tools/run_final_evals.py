"""Wait for the five 40-epoch pose models, then run the full evaluation suite and summary."""
import json
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "Scripts" / "python.exe"
PARTS = ("obj_000002", "obj_000004", "obj_000008", "obj_000016", "obj_000017")
MARKER = ROOT / "work/models_kp5_v5_40/training_summary.json"
LOGS = ROOT / "work/logs"
LOGS.mkdir(parents=True, exist_ok=True)


def run(name, args):
    print(f"START {name} {time.strftime('%H:%M:%S')}", flush=True)
    with (LOGS / f"{name}.log").open("w", encoding="utf-8") as log:
        code = subprocess.run([str(PY), "-u", *args], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
    print(f"END {name} code={code} {time.strftime('%H:%M:%S')}", flush=True)
    return code


while not MARKER.is_file():
    print(f"waiting for {MARKER.name} {time.strftime('%H:%M:%S')}", flush=True)
    time.sleep(120)

# 1. synthetic test on the original 3-variant split (comparable with the release)
for part in PARTS:
    run(f"eval_{part}", ["tools/eval_run.py", "--weights", f"work/models_kp5_v5_40/{part}_y11s_best.pt",
                         "--data", f"work/crops/kp5/{part}/data.yaml", "--split", "test",
                         "--imgsz", "256", "--device", "0", "--out", "work/eval/pose_v5",
                         "--name", f"{part}_test"])

# 2. stage the improved models and run the real KP5 cascade
real = ROOT / "work/models_real_v5"
(real / "kp5").mkdir(parents=True, exist_ok=True)
shutil.copy2(ROOT / "work/models_detect/detect_yolo11s_parts15_v2ft640.pt", real / "detect_yolo11s_parts15_v2_best.pt")
for part in PARTS:
    shutil.copy2(ROOT / f"work/models_kp5_v5_40/{part}_y11s_best.pt", real / "kp5" / f"{part}_y11s_best.pt")
run("kp5_real_v5", ["tools/kp5_real_improved.py", "--val", "work/xyzibd_val/val",
                    "--models-zip", "downloads/xyzibd/xyzibd_models.zip",
                    "--keypoints", ".tmp/assets/xyzibd-kp5-v1__xyzibd-kp5-v1-metadata/xyzibd_kp5/keypoints.json",
                    "--weights", "work/models_real_v5", "--det-imgsz", "640",
                    "--depth-weights", "work/runs/depth/fixed_gv3/best.pt",
                    "work/runs/depth/ens_lr7/best.pt", "work/runs/depth/ens_lr15/best.pt",
                    "--fuse", "znet", "--frames-from", "docs/kp5_real_manifest.json",
                    "--out", "work/eval/kp5_real_v5", "--device", "0", "--threads", "6"])

# 3. table 3 with the new gear model and the depth ensemble
shutil.copy2(ROOT / "work/models_kp5_v5_40/obj_000002_y11s_best.pt",
             ROOT / "work/paper_repo_gear/models/kp5/obj_000002_y11s_best.pt")
run("table3_v5", ["work/paper_repo_gear/reproduce_table3.py", "--xyzibd", "work/xyzibd_val",
                  "--repo", "work/paper_repo_gear", "--threads", "6"])

summary = dict(
    pose_test={p: json.loads((ROOT / f"work/eval/pose_v5/{p}_test.json").read_text())["results"]
               for p in PARTS if (ROOT / f"work/eval/pose_v5/{p}_test.json").is_file()},
    kp5_real=(json.loads((ROOT / "work/eval/kp5_real_v5/summary.json").read_text())
              if (ROOT / "work/eval/kp5_real_v5/summary.json").is_file() else None),
    table3=str(ROOT / "work/eval/table3_reproduced.csv"),
)
(ROOT / "work/eval/improved_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
print("FINAL EVALS DONE", flush=True)
