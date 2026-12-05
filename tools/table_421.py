"""Compute Table 4.21 style pose metrics for the 800-frame comparison."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT / "pose-test-200"
MODELS_ZIP_PLY = ROOT / ".tmp" / "obj_000002.ply"


def wilson(successes, total, z=1.96):
    if total == 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def quantiles(values):
    if not values:
        return None
    arr = np.asarray(values, dtype=float)
    return float(np.median(arr)), float(np.percentile(arr, 25)), float(np.percentile(arr, 75))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, default=WORKSPACE)
    parser.add_argument("--ours", type=Path, default=ROOT / "ours_test200.json")
    parser.add_argument("--out-csv", type=Path, default=ROOT / "docs" / "results" / "table421_per_frame.csv")
    parser.add_argument("--out-summary", type=Path, default=ROOT / "docs" / "results" / "table421_summary.csv")
    parser.add_argument("--points", type=int, default=1000)
    args = parser.parse_args()

    manifest = json.loads((args.workspace / "manifest.json").read_text(encoding="utf-8"))
    ours = json.loads(args.ours.read_text(encoding="utf-8"))
    info = manifest["models_info"]
    syms = [np.eye(3)] + [np.array(s, dtype=float).reshape(4, 4)[:3, :3] for s in info["symmetries_discrete"]]
    diameter = float(info["diameter"])
    max_size = float(max(info["size_x"], info["size_y"], info["size_z"]))

    mesh = trimesh.load(str(MODELS_ZIP_PLY), force="mesh")
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    step = max(1, len(vertices) // args.points)
    points = vertices[::step][: args.points]

    def rot_err(r1, r2):
        best = 180.0
        for s in syms:
            m = r1 @ s @ r2.T
            angle = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(m) - 1) / 2))))
            best = min(best, angle)
        return best

    def add_s(gt_r, gt_t, pred_r, pred_t):
        """Mean nearest-neighbour distance from GT points to predicted points (ADD-S)."""
        gt_points = points @ gt_r.T + gt_t
        pred_points = points @ pred_r.T + pred_t
        tree = cKDTree(pred_points)
        dist, _ = tree.query(gt_points, k=1)
        return float(dist.mean())

    rows = []
    for frame in manifest["frames"]:
        fid = frame["frame_id"]
        gt_r = np.array(frame["R"], dtype=float)
        gt_t = np.array(frame["t_mm"], dtype=float)
        poses = {"ours": ours.get(fid)}
        out_path = args.workspace / "examples" / fid / "outputs" / "object_data.json"
        mega_pose = None
        if out_path.is_file():
            data = json.loads(out_path.read_text(encoding="utf-8"))
            if data:
                quat, trans = data[0]["TWO"]
                mega_pose = {"R": Rotation.from_quat(quat).as_matrix(), "t_mm": np.asarray(trans) * 1000.0}
        poses["megapose"] = mega_pose
        for method, pose in poses.items():
            row = {"frame_id": fid, "level": frame["visibility_level"], "visibility": frame["visibility"],
                   "source": frame.get("source"), "synthesised": bool(frame.get("synthesised")), "method": method,
                   "issued": pose is not None, "rot_deg": None, "trans_mm": None, "trans_pct": None,
                   "add_s_mm": None, "success": None, "iou": None}
            if pose is not None:
                r = np.array(pose["R"], dtype=float)
                t = np.array(pose["t_mm"], dtype=float)
                row["rot_deg"] = rot_err(r, gt_r)
                err = float(np.linalg.norm(t - gt_t))
                row["trans_mm"] = err
                row["trans_pct"] = err / max_size * 100.0
                value = add_s(gt_r, gt_t, r, t)
                row["add_s_mm"] = value
                row["success"] = value <= 7.4
            rows.append(row)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = __import__("csv").DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = []
    for method in ("ours", "megapose"):
        for level in (100, 75, 50, 25, "all"):
            subset = [r for r in rows if r["method"] == method and (level == "all" or r["level"] == level)]
            issued = [r for r in subset if r["issued"]]
            with_metrics = [r for r in issued if r["add_s_mm"] is not None]
            success = sum(1 for r in with_metrics if r["success"])
            low, high = wilson(success, len(subset))
            entry = {"method": method, "level": level, "frames": len(subset), "issued": len(issued),
                     "metrics_frames": len(with_metrics),
                     "success": success,
                     "success_pct": success / len(subset) * 100 if subset else None,
                     "success_ci_low": low * 100, "success_ci_high": high * 100,
                     "rot": quantiles([r["rot_deg"] for r in with_metrics]),
                     "trans_mm": quantiles([r["trans_mm"] for r in with_metrics]),
                     "trans_pct": quantiles([r["trans_pct"] for r in with_metrics]),
                     "add_s": quantiles([r["add_s_mm"] for r in with_metrics])}
            summary.append(entry)

    # pairwise: frames where both methods issued a pose
    ours_by_frame = {r["frame_id"]: r for r in rows if r["method"] == "ours"}
    mega_by_frame = {r["frame_id"]: r for r in rows if r["method"] == "megapose"}
    pairwise = []
    for level in (100, 75, 50, 25, "all"):
        ids = [fid for fid, r in ours_by_frame.items()
               if r["issued"] and mega_by_frame[fid]["issued"]
               and (level == "all" or r["level"] == level)]
        entry = {"level": level, "common": len(ids)}
        for key in ("rot_deg", "trans_mm", "trans_pct", "add_s_mm"):
            entry[f"ours_{key}"] = quantiles([ours_by_frame[fid][key] for fid in ids])
            entry[f"mega_{key}"] = quantiles([mega_by_frame[fid][key] for fid in ids])
        entry["ours_success"] = sum(1 for fid in ids if ours_by_frame[fid]["success"]) / len(ids) * 100 if ids else None
        entry["mega_success"] = sum(1 for fid in ids if mega_by_frame[fid]["success"]) / len(ids) * 100 if ids else None
        pairwise.append(entry)

    with args.out_summary.open("w", newline="", encoding="utf-8") as handle:
        fields = ["method", "level", "frames", "issued", "metrics_frames", "success", "success_pct",
                  "success_ci_low", "success_ci_high",
                  "rot_med", "rot_q1", "rot_q3", "trans_med", "trans_q1", "trans_q3",
                  "pct_med", "pct_q1", "pct_q3", "adds_med", "adds_q1", "adds_q3"]
        writer = __import__("csv").DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for e in summary:
            row = {"method": e["method"], "level": e["level"], "frames": e["frames"], "issued": e["issued"],
                   "metrics_frames": e["metrics_frames"], "success": e["success"],
                   "success_pct": round(e["success_pct"], 2) if e["success_pct"] is not None else None,
                   "success_ci_low": round(e["success_ci_low"], 2), "success_ci_high": round(e["success_ci_high"], 2)}
            for key, prefix in (("rot", "rot"), ("trans_mm", "trans"), ("trans_pct", "pct"), ("add_s", "adds")):
                q = e[key]
                row[f"{prefix}_med"] = round(q[0], 3) if q else None
                row[f"{prefix}_q1"] = round(q[1], 3) if q else None
                row[f"{prefix}_q3"] = round(q[2], 3) if q else None
            writer.writerow(row)

    pair_path = args.out_summary.with_name("table421_pairwise.csv")
    with pair_path.open("w", newline="", encoding="utf-8") as handle:
        fields = ["level", "common"]
        for side in ("ours", "mega"):
            fields += [f"{side}_rot_med", f"{side}_rot_q1", f"{side}_rot_q3",
                       f"{side}_trans_med", f"{side}_trans_q1", f"{side}_trans_q3",
                       f"{side}_adds_med", f"{side}_adds_q1", f"{side}_adds_q3", f"{side}_success_pct"]
        writer = __import__("csv").DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for e in pairwise:
            row = {"level": e["level"], "common": e["common"],
                   "ours_success_pct": round(e["ours_success"], 2) if e["ours_success"] is not None else None,
                   "mega_success_pct": round(e["mega_success"], 2) if e["mega_success"] is not None else None}
            for side in ("ours", "mega"):
                for key, prefix in (("rot_deg", "rot"), ("trans_mm", "trans"), ("add_s_mm", "adds")):
                    q = e[f"{side}_{key}"]
                    row[f"{side}_{prefix}_med"] = round(q[0], 3) if q else None
                    row[f"{side}_{prefix}_q1"] = round(q[1], 3) if q else None
                    row[f"{side}_{prefix}_q3"] = round(q[2], 3) if q else None
            writer.writerow(row)
    print("rows", len(rows), "summary rows", len(summary), "pairwise rows", len(pairwise))


if __name__ == "__main__":
    main()
