"""Score GDR-Net predictions against BOP ground truth (symmetry-aware rotation, translation in mm).

Usage:
    python tools/eval_gdrnet_predictions.py \
        --preds .tmp/gdrnet_src/GDR-Net-main/output/xyzibd_full/inference_/xyzibd_test/a6-cPnP-xyzibd_xyzibd_test_preds.pkl \
        --bop-root datasets/BOP_DATASETS/xyzibd
"""
import argparse
import csv
import json
import math
import pickle
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_syms(bop_root):
    info = json.loads((bop_root / "models" / "models_info.json").read_text(encoding="utf-8"))
    entry = info["2"]
    syms = [np.eye(3)]
    for sym in entry.get("symmetries_discrete", []):
        syms.append(np.array(sym, dtype=float).reshape(4, 4)[:3, :3])
    return syms


def rot_err(r_pred, r_gt, syms):
    """Smallest geodesic angle over the object symmetries (degrees)."""
    best = 180.0
    for sym in syms:
        m = r_pred @ sym @ r_gt.T
        angle = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(m) - 1) / 2))))
        best = min(best, angle)
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preds", type=Path, required=True)
    parser.add_argument("--bop-root", type=Path, default=ROOT / "datasets" / "BOP_DATASETS" / "xyzibd")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "results" / "gdrnet_test_metrics.csv")
    args = parser.parse_args()

    with args.preds.open("rb") as handle:
        predictions = pickle.load(handle)["obj_000002"]
    syms = load_syms(args.bop_root)

    rows = []
    for key, value in predictions.items():
        nums = re.findall(r"\d{4,6}", str(key))
        scene_id, im_id = int(nums[-2]), int(nums[-1])
        gt_path = args.bop_root / "test" / f"{scene_id:06d}" / "scene_gt.json"
        gt = json.loads(gt_path.read_text(encoding="utf-8"))[str(im_id)][0]
        gt_r = np.array(gt["cam_R_m2c"], dtype=float).reshape(3, 3)
        gt_t = np.array(gt["cam_t_m2c"], dtype=float) / 1000.0
        pred_r = np.array(value["R"], dtype=float).reshape(3, 3)
        pred_t = np.array(value["t"], dtype=float).reshape(3)
        rows.append({
            "scene_im": f"{scene_id}/{im_id}",
            "rot_deg": round(rot_err(pred_r, gt_r, syms), 3),
            "trans_mm": round(float(np.linalg.norm(pred_t - gt_t) * 1000.0), 3),
        })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["scene_im", "rot_deg", "trans_mm"])
        writer.writeheader()
        writer.writerows(rows)

    rot = np.array([row["rot_deg"] for row in rows])
    trans = np.array([row["trans_mm"] for row in rows])
    summary = {
        "instances": len(rows),
        "rot_median_deg": round(float(np.median(rot)), 2),
        "rot_q1_deg": round(float(np.percentile(rot, 25)), 2),
        "rot_q3_deg": round(float(np.percentile(rot, 75)), 2),
        "trans_median_mm": round(float(np.median(trans)), 2),
        "trans_q1_mm": round(float(np.percentile(trans, 25)), 2),
        "trans_q3_mm": round(float(np.percentile(trans, 75)), 2),
        "precise_5mm_5deg": int(np.sum((trans < 5) & (rot < 5))),
    }
    print(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    main()
