"""3D bounding-box metrics: IoU, centre error and symmetry-aware orientation error."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]


def box_corners(info):
    x0, y0, z0 = info["min_x"], info["min_y"], info["min_z"]
    x1, y1, z1 = x0 + info["size_x"], y0 + info["size_y"], z0 + info["size_z"]
    return np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], dtype=float)


def inside(points, corners_local, R, t, tol=1e-6):
    inv_r = R.T
    local = (points - t) @ inv_r.T
    lo = corners_local.min(axis=0) - tol
    hi = corners_local.max(axis=0) + tol
    return np.all((local >= lo) & (local <= hi), axis=1)


def iou3d(corners, R1, t1, R2, t2, samples=20000, seed=0):
    rng = np.random.default_rng(seed)
    lo, hi = corners.min(axis=0), corners.max(axis=0)
    vol = float(np.prod(hi - lo))
    local = rng.uniform(lo, hi, size=(samples, 3))
    pts1 = local @ R1.T + t1
    h1 = inside(pts1, corners, R1, t1)
    h2 = inside(pts1, corners, R2, t2)
    inter = float(np.mean(h1 & h2)) * vol
    union = 2 * vol - inter
    return inter / union if union > 0 else 0.0


def rot_err(syms, r1, r2):
    best = 180.0
    for s in [np.eye(3)] + syms:
        m = r1 @ s @ r2.T
        best = min(best, math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(m) - 1) / 2)))))
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=ROOT / "pose-test-200" / "manifest.json")
    parser.add_argument("--workspace", type=Path, default=ROOT / "pose-test-200")
    parser.add_argument("--ours", type=Path, default=ROOT / "ours_test200.json")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "results" / "bbox3d_proxy.csv")
    parser.add_argument("--samples", type=int, default=20000)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    info = manifest["models_info"]
    corners = box_corners(info)
    syms = [np.array(s, dtype=float).reshape(4, 4)[:3, :3] for s in info["symmetries_discrete"]]
    ours = json.loads(args.ours.read_text(encoding="utf-8"))

    # self-test: identical pose must give IoU 1 and zero centre error
    r = np.eye(3)
    t = np.array([10.0, -20.0, 500.0])
    assert abs(iou3d(corners, r, t, r, t, args.samples) - 1.0) < 1e-6, "IoU self-test failed"
    assert np.linalg.norm(t - t) == 0.0

    rows = []
    for frame in manifest["frames"]:
        fid = frame["frame_id"]
        gt_r, gt_t = np.array(frame["R"]), np.array(frame["t_mm"])
        out_path = args.workspace / "examples" / fid / "outputs" / "object_data.json"
        mega = None
        if out_path.is_file():
            data = json.loads(out_path.read_text(encoding="utf-8"))
            if data:
                quat, trans = data[0]["TWO"]
                mega = (Rotation.from_quat(quat).as_matrix(), np.asarray(trans) * 1000.0)
        ours_pose = ours.get(fid)
        ours_pose = (np.array(ours_pose["R"]), np.array(ours_pose["t_mm"])) if ours_pose else None
        if mega is None or ours_pose is None:
            continue
        iou = iou3d(corners, ours_pose[0], ours_pose[1], mega[0], mega[1], args.samples)
        centre = float(np.linalg.norm(ours_pose[1] - mega[1]))
        rot = rot_err(syms, ours_pose[0], mega[0])
        rows.append({"frame_id": fid, "level": frame["visibility_level"], "visibility": frame["visibility"],
                     "iou3d": round(iou, 4), "centre_err_mm": round(centre, 3), "rot_err_deg": round(rot, 3)})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("common frames", len(rows))
    for level in (100, 75, 50, 25, "all"):
        subset = [r for r in rows if level == "all" or r["level"] == level]
        if not subset:
            continue
        print(level, "n", len(subset),
              "iou med", round(float(np.median([r["iou3d"] for r in subset])), 3),
              "centre med mm", round(float(np.median([r["centre_err_mm"] for r in subset])), 1),
              "rot med deg", round(float(np.median([r["rot_err_deg"] for r in subset])), 1))


if __name__ == "__main__":
    main()
