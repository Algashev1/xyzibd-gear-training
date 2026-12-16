"""Train fixed-window depth refiners for KP5 parts 4/8/16/17 and stage them for the cascade."""
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "Scripts" / "python.exe"
CODE = ROOT / "downloads/xyzibd-gear-depth-v4__train_depth_v4.py"
PARTS = (4, 8, 16, 17)


def main():
    stage = ROOT / "work/models_depth_parts"
    for part in PARTS:
        out = ROOT / f"work/runs/depth/part_obj_{part:06d}"
        out.mkdir(parents=True, exist_ok=True)
        log = ROOT / "work/logs" / f"depth_part_{part:06d}.log"
        print(f"START depth obj_{part:06d} {time.strftime('%H:%M:%S')}", flush=True)
        with log.open("w", encoding="utf-8") as handle:
            code = subprocess.run([
                str(PY), "-u", str(CODE), "--data", str(ROOT / f"work/depth/parts/obj_{part:06d}"),
                "--out", str(out), "--mode", "fixed", "--size", "224", "--epochs", "12",
                "--batch", "128", "--workers", "8", "--device", "cuda",
                "--variants", "gt,jit", "--sources", "kp5"], cwd=ROOT, stdout=handle,
                stderr=subprocess.STDOUT).returncode
        print(f"END depth obj_{part:06d} code={code}", flush=True)
        best = out / "best.pt"
        if best.is_file():
            (stage / f"obj_{part:06d}").mkdir(parents=True, exist_ok=True)
            shutil.copy2(best, stage / f"obj_{part:06d}" / "best.pt")
    print("DEPTH PARTS DONE", flush=True)


if __name__ == "__main__":
    main()
