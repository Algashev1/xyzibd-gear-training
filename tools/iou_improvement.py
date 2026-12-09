"""Recount per-frame IoU wins between two configurations/methods (NTS check §9).

The dissertation quotes "90 % of frames improved" for a base vs modified configuration, but the
original manifest and the pairing rule are not in the repository. This tool therefore reports two
counts for every available pairwise source:

* strict  - only frames where both configurations issued an IoU (complete pairs);
* zero fill - frames where exactly one side issued are counted as a win for the other side, and
  frames with no result at all are counted as ties.

The published 90 % figure cannot be reproduced from the data in this repository; this file only
records the recount that is possible.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _value(row, key):
    raw = (row or {}).get(key, "")
    return float(raw) if raw not in ("", None) else 0.0


def pair_rows(rows, left_key, right_key, left_name, right_name):
    by_frame = defaultdict(dict)
    for row in rows:
        by_frame[row["frame_id"]][row[left_key]] = row
    pairs = []
    for frame_id, entry in by_frame.items():
        left = entry.get(left_name)
        right = entry.get(right_name)
        if left is None or right is None:
            continue
        left_val = _value(left, right_key)
        right_val = _value(right, right_key)
        def _ok(row):
            has_value = row.get(right_key, "") not in ("", None)
            issued = row.get("issued")
            return has_value and (issued is None or issued == "True")
        left_ok = _ok(left)
        right_ok = _ok(right)
        pairs.append((frame_id, left_val, right_val, left_ok, right_ok))
    return pairs


def count_strict(pairs):
    complete = [(l, r) for _, l, r, li, ri in pairs if li and ri]
    wins = sum(1 for l, r in complete if r > l)
    ties = sum(1 for l, r in complete if r == l)
    return len(complete), wins, ties, len(complete) - wins - ties


def count_zero_fill(pairs):
    wins = ties = losses = 0
    for _, left_iou, right_iou, left_issued, right_issued in pairs:
        left = left_iou if left_issued else 0.0
        right = right_iou if right_issued else 0.0
        if right > left:
            wins += 1
        elif right == left:
            ties += 1
        else:
            losses += 1
    return wins + ties + losses, wins, ties, losses


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ransac", type=Path, default=ROOT / ".tmp" / "ransac_metrics.csv")
    parser.add_argument("--note", type=Path, default=ROOT / ".tmp" / "note_metrics.csv")
    parser.add_argument("--rescored", type=Path, default=ROOT / "docs" / "results" / "rescored_metrics.csv")
    parser.add_argument("--bbox3d", type=Path, default=ROOT / "docs" / "results" / "bbox3d_comparison.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "results" / "iou_improvement.csv")
    args = parser.parse_args()

    summary = []

    def add(comparison, left, right, pairs, note):
        strict_n, strict_w, strict_t, strict_l = count_strict(pairs)
        fill_n, fill_w, fill_t, fill_l = count_zero_fill(pairs)
        summary.append({
            "comparison": comparison, "base": left, "modified": right,
            "frames_paired": len(pairs),
            "strict_frames": strict_n, "strict_wins": strict_w, "strict_ties": strict_t,
            "strict_losses": strict_l,
            "strict_share_wins_pct": round(strict_w / strict_n * 100, 1) if strict_n else 0.0,
            "zero_fill_frames": fill_n, "zero_fill_wins": fill_w, "zero_fill_ties": fill_t,
            "zero_fill_losses": fill_l,
            "zero_fill_share_wins_pct": round(fill_w / fill_n * 100, 1) if fill_n else 0.0,
            "note": note,
        })

    if args.ransac.is_file() and args.note.is_file():
        left_rows = list(csv.DictReader(args.ransac.open(encoding="utf-8")))
        right_rows = list(csv.DictReader(args.note.open(encoding="utf-8")))
        merged = []
        for row in left_rows:
            merged.append({**row, "frame_id": row["frame_id"], "method": "base"})
        for row in right_rows:
            merged.append({**row, "frame_id": row["frame_id"], "method": "modified"})
        pairs = pair_rows(merged, "method", "iou_contour", "base", "modified")
        add("solver: RANSAC vs weighted LM (reconstruction)", "RANSAC", "weighted LM", pairs,
            "two configurations of our solver on the same 800 frames")

    if args.rescored.is_file():
        rows = list(csv.DictReader(args.rescored.open(encoding="utf-8")))
        pairs = pair_rows(rows, "method", "iou_contour", "megapose", "ours")
        add("ours vs MegaPose", "MegaPose", "ours", pairs,
            "published pairwise table 4.21 (contour IoU)")

    if args.bbox3d.is_file():
        rows = list(csv.DictReader(args.bbox3d.open(encoding="utf-8")))
        pairs = pair_rows(rows, "method", "iou", "baseline", "ours")
        add("cascade vs ResNet-18 baseline", "baseline", "cascade", pairs,
            "3D IoU from docs/results/bbox3d_comparison.csv")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
