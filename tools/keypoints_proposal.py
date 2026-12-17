"""Propose new keypoint sets for problematic KP5 parts and visualise them on real frames.

Bushing (obj_000017): the old 12 points are a C6 orbit (6 holes + 6 bottom points), so the network
cannot resolve the cyclic labelling. The new set uses two axis points plus one pair of opposite holes
and the two bottom points below them: the remaining ambiguity is only a 180-degree symmetry of the
keypoint set, which is an actual symmetry of the part.
Rim bolt (obj_000008): keep the original 10 points and add four points on the ring circle at 45/135/
225/315 degrees to better constrain the ring plane and scale.
"""
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / ".tmp/assets/xyzibd-kp5-v1__xyzibd-kp5-v1-metadata/xyzibd_kp5/keypoints.json"
REAL = ROOT / "work/xyzibd_val/val"
SCENES = {8: "000020", 17: "000005"}


def build():
    data = json.loads(META.read_text(encoding="utf-8"))
    objects = data["objects"]
    bottom = [(17.333, 3.056), (6.02, 16.539), (-11.313, 13.482),
              (-17.333, -3.056), (-6.02, -16.539), (11.313, -13.482)]
    rim = []
    for x, y in bottom:
        angle = math.atan2(y, x)
        rim.append([round(27 * math.cos(angle), 3), round(27 * math.sin(angle), 3), 22.35])
    objects["17"] = {
        "name": "Втулка фланцевая",
        "points": ([{"label": f"низ втулки {i}", "xyz": [x, y, 0.5]}
                     for i, (x, y) in enumerate(bottom, 1)]
                    + [{"label": f"верхний обод {i}", "xyz": xyz}
                       for i, xyz in enumerate(rim, 1)]),
        "label_symmetry": {"axis": [0, 0, 1], "order": 6},
    }
    ring = 25.0
    centre_z = 26.0
    extra = []
    for side_y in (1, -1):
        for side_z in (1, -1):
            extra.append({"label": f"кольцо, {45 if side_z > 0 else -45}°, сторона {side_y}",
                          "xyz": [0.0, side_y * ring * math.sin(math.radians(45)),
                                  centre_z + side_z * ring * math.cos(math.radians(45))]})
    objects["8"] = {
        "name": "Рым-болт",
        "points": objects["8"]["points"] + extra,
        "label_symmetry": {"axis": [0, 0, 1], "order": 2},
    }
    out = ROOT / "work/keypoints_proposal.json"
    out.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return data, out


def project(points, R, t, K):
    P = points @ R.T + t
    uv = P @ K.T
    return uv[:, :2] / uv[:, 2:], P[:, 2]


def panel(part, specs, R, t, K, image, mask, box, title):
    P = np.array([p["xyz"] for p in specs], float)
    uv, z = project(P, R, t, K)
    x, y, w, h = box
    m = 0.25
    x0, y0 = max(0, int(x - m * w)), max(0, int(y - m * h))
    x1, y1 = min(image.shape[1], int(x + w * (1 + m))), min(image.shape[0], int(y + h * (1 + m)))
    k = 420 / max(x1 - x0, y1 - y0)
    crop = cv2.resize(image[y0:y1, x0:x1], (int((x1 - x0) * k), int((y1 - y0) * k)))
    for i, (u, v, zz) in enumerate(zip(uv[:, 0], uv[:, 1], z), 1):
        if zz <= 0:
            continue
        cx, cy = int((u - x0) * k), int((v - y0) * k)
        if not (0 <= cx < crop.shape[1] and 0 <= cy < crop.shape[0]):
            continue
        cv2.circle(crop, (cx, cy), 5, (0, 0, 0), -1)
        cv2.circle(crop, (cx, cy), 3, (0, 255, 0), -1)
        cv2.putText(crop, str(i), (cx + 6, cy - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(crop, str(i), (cx + 6, cy - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    rgb = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(rgb)
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 18)
    draw.rectangle([0, 0, rgb.width, 26], fill=(0, 0, 0))
    draw.text((6, 2), title, fill=(255, 255, 255), font=font)
    return cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)


def main():
    data, _ = build()
    rows = []
    for part in (17, 8):
        specs = data["objects"][str(part)]["points"]
        scene = REAL / SCENES[part]
        gt = json.loads((scene / "scene_gt_xyz.json").read_text())
        info = json.loads((scene / "scene_gt_info_xyz.json").read_text())
        cams = json.loads((scene / "scene_camera_xyz.json").read_text())
        best = None
        for view in sorted(gt, key=int):
            for index, (g, i) in enumerate(zip(gt[view], info[view], strict=True)):
                if g["obj_id"] != part or i["visib_fract"] < 0.2:
                    continue
                area = i["bbox_visib"][2] * i["bbox_visib"][3]
                if best is None or area > best[0]:
                    best = (area, view, index, g, i)
        _, view, index, g, i = best
        K = np.asarray(cams[view]["cam_K"], float).reshape(3, 3)
        R = np.asarray(g["cam_R_m2c"], float).reshape(3, 3)
        t = np.asarray(g["cam_t_m2c"], float)
        image = cv2.imread(str(scene / "gray_xyz" / f"{int(view):06d}.png"))
        mask = cv2.imread(str(scene / "mask_visib_xyz" / f"{int(view):06d}_{index:06d}.png"), cv2.IMREAD_GRAYSCALE)
        rows.append(panel(part, specs, R, t, K, image, mask, i["bbox_visib"],
                          f"obj_{part:06d} — новый набор ({len(specs)} точек)"))
    # PnP consistency of the new sets on real GT poses (all points inside the image)
    for part in (17, 8):
        specs = data["objects"][str(part)]["points"]
        P = np.array([p["xyz"] for p in specs], float)
        scene = REAL / SCENES[part]
        gt = json.loads((scene / "scene_gt_xyz.json").read_text())
        info = json.loads((scene / "scene_gt_info_xyz.json").read_text())
        cams = json.loads((scene / "scene_camera_xyz.json").read_text())
        errs = []
        for view in sorted(gt, key=int):
            K = np.asarray(cams[view]["cam_K"], float).reshape(3, 3)
            for g, i in zip(gt[view], info[view], strict=True):
                if g["obj_id"] != part or i["visib_fract"] < 0.2:
                    continue
                R = np.asarray(g["cam_R_m2c"], float).reshape(3, 3)
                t = np.asarray(g["cam_t_m2c"], float)
                uv, z = project(P, R, t, K)
                keep = z > 0
                if keep.sum() < 4:
                    continue
                ok, rv, tv, inl = cv2.solvePnPRansac(P[keep], uv[keep].astype(np.float64), K, None,
                                                     iterationsCount=300, reprojectionError=3.0,
                                                     confidence=0.995, flags=cv2.SOLVEPNP_EPNP)
                if not ok or inl is None or len(inl) < 4:
                    continue
                Rhat = cv2.Rodrigues(rv)[0]
                cos = np.dot(Rhat @ np.array([0, 0, 1.]), R @ np.array([0, 0, 1.]))
                errs.append(math.degrees(math.acos(np.clip(cos, -1, 1))))
        if errs:
            print(f"obj_{part:06d}: PnP on GT points, axis error median {np.median(errs):.2f}°, "
                  f"n={len(errs)}")
    width = max(r.shape[1] for r in rows)
    rows = [cv2.copyMakeBorder(r, 0, 0, 0, width - r.shape[1], cv2.BORDER_CONSTANT, value=(30, 30, 30)) for r in rows]
    out = np.vstack(rows)
    out_path = ROOT / "work/eval/keypoints_proposal.png"
    cv2.imwrite(str(out_path), out)
    print("saved", out_path, out.shape)


if __name__ == "__main__":
    main()
