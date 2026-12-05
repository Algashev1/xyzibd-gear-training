"""Overlay the CAD bounding box in GT and MegaPose poses on pilot frames."""
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"C:\Users\Algashev\Documents\GitHub\xyzibd-gear-training")
PILOT = ROOT / "pose-pilot"
OUT = ROOT / ".tmp" / "overlays"
OUT.mkdir(parents=True, exist_ok=True)


def box_corners(info):
    x0, y0, z0 = info["min_x"], info["min_y"], info["min_z"]
    x1, y1, z1 = x0 + info["size_x"], y0 + info["size_y"], z0 + info["size_z"]
    return np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], dtype=float)


def project(points, R, t, K):
    cam = points @ R.T + t
    image = cam @ K.T
    return image[:, :2] / image[:, 2:3], cam[:, 2]


def draw_box(image, pts, color, scale=1):
    edges = [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)]
    for a, b in edges:
        cv2.line(image, tuple(np.round(pts[a] * scale).astype(int)), tuple(np.round(pts[b] * scale).astype(int)),
                 color, 2, cv2.LINE_AA)


def main():
    manifest = json.loads((PILOT / "manifest.json").read_text(encoding="utf-8"))
    info = manifest["models_info"]
    corners = box_corners(info)
    rows = []
    for frame in manifest["frames"]:
        fid = frame["frame_id"]
        example = PILOT / "examples" / fid
        image = cv2.imread(str(example / "image_rgb.png"))
        if image is None:
            continue
        camera = json.loads((example / "camera_data.json").read_text(encoding="utf-8"))
        k = np.array(camera["K"], dtype=float).reshape(3, 3)
        gt_pts, _ = project(corners, np.array(frame["R"]), np.array(frame["t_mm"]), k)
        out = json.loads((example / "outputs" / "object_data.json").read_text(encoding="utf-8"))[0]
        quat, trans = out["TWO"]
        from scipy.spatial.transform import Rotation
        r_mp = Rotation.from_quat(quat).as_matrix()
        mp_pts, _ = project(corners, r_mp, np.array(trans) * 1000.0, k)
        vis = image.copy()
        draw_box(vis, gt_pts, (0, 200, 0))
        draw_box(vis, mp_pts, (0, 0, 230))
        cv2.putText(vis, f"{fid} vis={frame['visibility_level']} green=GT blue=MegaPose", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        target = OUT / f"{fid}.png"
        cv2.imwrite(str(target), vis)
        rows.append(fid)
    print("wrote", len(rows), "overlays to", OUT)


if __name__ == "__main__":
    main()
