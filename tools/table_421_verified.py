"""Build Table 4.21 from the verified contour scores (rescored_metrics.csv)."""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESCORED = ROOT / "docs" / "results" / "rescored_metrics.csv"
PER_FRAME = ROOT / "docs" / "results" / "table421_per_frame.csv"
OUT_SUMMARY = ROOT / "docs" / "results" / "table421_verified_summary.csv"
OUT_TOLERANCE = ROOT / "docs" / "results" / "table421_measured_visibility.csv"


def quantiles(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    arr = np.asarray(values, dtype=float)
    return float(np.median(arr)), float(np.percentile(arr, 25)), float(np.percentile(arr, 75))


def summarise(rows, key, label):
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row) if key != "level_measured" else groups[row["visibility_bin"]].append(row)
    out = []
    for group, subset in groups.items():
        for method in ("ours", "megapose"):
            items = [r for r in subset if r["method"] == method]
            issued = [r for r in items if r["issued"] == "True"]
            adds = [float(r["adds_gt_to_pred_mm"]) for r in issued if r["adds_gt_to_pred_mm"] not in ("", "None")]
            iou = [float(r["iou_contour"]) for r in issued if r["iou_contour"] not in ("", "None")]
            rot = [float(r["rot_deg"]) for r in issued if r["rot_deg"] not in ("", "None")]
            trans = [float(r["trans_mm"]) for r in issued if r["trans_mm"] not in ("", "None")]
            pct = [float(r["trans_pct"]) for r in issued if r["trans_pct"] not in ("", "None")]
            success = sum(1 for r in items if r["success"] == "True")
            out.append({"group_key": label, "group": group, "method": method, "frames": len(items),
                        "issued": len(issued), "success": success,
                        "rot": quantiles(rot), "trans": quantiles(trans), "pct": quantiles(pct),
                        "adds": quantiles(adds), "iou": quantiles(iou)})
    return out


def main():
    frames = {}
    for row in csv.DictReader(PER_FRAME.open(newline="", encoding="utf-8")):
        frames.setdefault(row["frame_id"], {})[row["method"]] = row
    rows = []
    for row in csv.DictReader(RESCORED.open(newline="", encoding="utf-8")):
        fid = row["frame_id"]
        per = frames.get(fid, {}).get(row["method"], {})
        row["rot_deg"] = per.get("rot_deg")
        row["trans_mm"] = per.get("trans_mm")
        row["trans_pct"] = per.get("trans_pct")
        row["success"] = per.get("success")
        measured = float(row["measured_visibility_pct"])
        row["visibility_bin"] = next((lvl for lvl in (100, 75, 50, 25) if abs(measured - lvl) <= 2.5), "out")
        rows.append(row)

    summary = summarise(rows, "level", "level")
    tolerance = summarise(rows, "level_measured", "measured")

    by_frame = defaultdict(dict)
    for row in rows:
        by_frame[row["frame_id"]][row["method"]] = row
    pairwise = []
    for level in (100, 75, 50, 25, "all"):
        ids = [fid for fid, pair in by_frame.items()
               if set(pair) == {"ours", "megapose"} and pair["ours"]["issued"] == "True"
               and pair["megapose"]["issued"] == "True"
               and (level == "all" or pair["ours"]["level"] == str(level))]
        entry = {"level": level, "common": len(ids)}
        for method in ("ours", "megapose"):
            subset = [by_frame[fid][method] for fid in ids]
            for key in ("rot_deg", "trans_mm", "adds_gt_to_pred_mm", "iou_contour"):
                entry[f"{method}_{key}"] = quantiles([float(r[key]) for r in subset if r[key] not in ("", "None")])
        pairwise.append(entry)
    fields = ["group_key", "group", "method", "frames", "issued", "success",
              "rot_med", "rot_q1", "rot_q3", "trans_med", "trans_q1", "trans_q3",
              "pct_med", "pct_q1", "pct_q3", "adds_med", "adds_q1", "adds_q3",
              "iou_med", "iou_q1", "iou_q3"]
    for path, data in ((OUT_SUMMARY, summary), (OUT_TOLERANCE, tolerance)):
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for e in data:
                row = {k: e[k] for k in ("group_key", "group", "method", "frames", "issued", "success")}
                for key, prefix in (("rot", "rot"), ("trans", "trans"), ("pct", "pct"), ("adds", "adds"), ("iou", "iou")):
                    q = e[key]
                    row[f"{prefix}_med"] = round(q[0], 3) if q else None
                    row[f"{prefix}_q1"] = round(q[1], 3) if q else None
                    row[f"{prefix}_q3"] = round(q[2], 3) if q else None
                writer.writerow(row)
    print("saved", OUT_SUMMARY, "and", OUT_TOLERANCE)
    pair_path = ROOT / "docs" / "results" / "table421_verified_pairwise.csv"
    with pair_path.open("w", newline="", encoding="utf-8") as handle:
        fields = ["level", "common"]
        for side in ("ours", "megapose"):
            for key in ("rot_deg", "trans_mm", "adds_gt_to_pred_mm", "iou_contour"):
                fields += [f"{side}_{key}_med", f"{side}_{key}_q1", f"{side}_{key}_q3"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for e in pairwise:
            row = {"level": e["level"], "common": e["common"]}
            for side in ("ours", "megapose"):
                for key in ("rot_deg", "trans_mm", "adds_gt_to_pred_mm", "iou_contour"):
                    q = e[f"{side}_{key}"]
                    row[f"{side}_{key}_med"] = round(q[0], 3) if q else None
                    row[f"{side}_{key}_q1"] = round(q[1], 3) if q else None
                    row[f"{side}_{key}_q3"] = round(q[2], 3) if q else None
            writer.writerow(row)
    print("saved", pair_path)


if __name__ == "__main__":
    main()
