"""Train the 15-class XYZ-IBD parts detector (YOLO11s, 512) on Parts v2, fine-tuning Parts v1 weights."""
import argparse
import json
import time
from pathlib import Path

import torch
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("work/datasets/xyzibd_parts_v2/detect/data.yaml"))
    ap.add_argument("--init", type=Path, default=Path("models/detect_yolo11s_parts15_best.pt"))
    ap.add_argument("--runs", type=Path, default=Path("work/runs/parts"))
    ap.add_argument("--models", type=Path, default=Path("work/models_detect"))
    ap.add_argument("--weights-name", default="detect_yolo11s_parts15_v2_best.pt")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--device", default="0")
    ap.add_argument("--name", default="y11s_512_v2ft")
    ap.add_argument("--lr0", type=float, default=0.003)
    a = ap.parse_args()

    a.models.mkdir(parents=True, exist_ok=True)
    a.runs.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)
    model = YOLO(str(a.init.resolve(strict=True)) if a.init.exists() else str(a.init))
    start = time.perf_counter()
    model.train(data=str(a.data.resolve()), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
                device=a.device, workers=a.workers, cache="ram", patience=a.patience,
                project=str(a.runs.resolve()), name=a.name, exist_ok=True,
                close_mosaic=10, fliplr=.5, flipud=.5, lr0=a.lr0, seed=17, amp=True, plots=False)
    print(f"run: {model.trainer.save_dir} elapsed {time.perf_counter() - start:.0f}s", flush=True)
    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    if best.is_file():
        import shutil
        shutil.copy2(best, a.models / a.weights_name)
    results = Path(model.trainer.save_dir) / "results.csv"
    if results.is_file():
        import shutil
        shutil.copy2(results, a.models / "results.csv")
    (a.models / "run_summary.json").write_text(json.dumps(dict(run=str(model.trainer.save_dir)), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
