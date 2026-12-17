"""Visualise the five KP5 keypoint registries on real and synthetic frames (numbered points)."""
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
KP = ROOT / ".tmp/assets/xyzibd-kp5-v1__xyzibd-kp5-v1-metadata/xyzibd_kp5/keypoints.json"
REAL = ROOT / "work/xyzibd_val/val"
SYN = ROOT / "work/datasets/xyzibd_kp5"
PARTS = [2, 4, 8, 16, 17]
SCENES = {2: "000010", 4: "000040", 8: "000020", 16: "000000", 17: "000005"}
TITLES = {2: "Шестерня", 4: "Фланец", 8: "Рым-болт",
          16: "Шаровой палец", 17: "Втулка"}


def point3d(spec, R, t):
    if "xyz" in spec:
        return R @ np.asarray(spec["xyz"], float) + t
    c = spec["contour"]
    centre = R @ np.asarray(c["center"], float) + t
    axis = R @ np.asarray(c["axis"], float)
    edge = np.cross(axis, centre)
    edge /= max(np.linalg.norm(edge), 1e-9)
    return centre + c["side"] * c["radius"] * edge


def add_title(image, text):
    rgb = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(rgb)
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 18)
    draw.rectangle([0, 0, rgb.width, 26], fill=(0, 0, 0))
    draw.text((6, 2), text, fill=(255, 255, 255), font=font)
    return cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)


def crop_draw(image, box, points, labels, title, size=420):
    x, y, w, h = box
    m = 0.25
    x0, y0 = max(0, int(x - m * w)), max(0, int(y - m * h))
    x1, y1 = min(image.shape[1], int(x + w * (1 + m))), min(image.shape[0], int(y + h * (1 + m)))
    k = size / max(x1 - x0, y1 - y0)
    crop = cv2.resize(image[y0:y1, x0:x1], (int((x1 - x0) * k), int((y1 - y0) * k)))
    for (px, py), (label, colour) in zip(points, labels):
        cx, cy = int((px - x0) * k), int((py - y0) * k)
        if not (0 <= cx < crop.shape[1] and 0 <= cy < crop.shape[0]):
            continue
        cv2.circle(crop, (cx, cy), 6, (0, 0, 0), -1)
        cv2.circle(crop, (cx, cy), 4, colour, -1)
        cv2.putText(crop, str(label), (cx + 7, cy - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(crop, str(label), (cx + 7, cy - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)
    cv2.rectangle(crop, (0, 0), (crop.shape[1] - 1, 26), (0, 0, 0), -1)
    return add_title(crop, title)


def real_panel(part, specs):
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
    _, view, instance, g, i = best
    K = np.asarray(cams[view]["cam_K"], float).reshape(3, 3)
    R = np.asarray(g["cam_R_m2c"], float).reshape(3, 3)
    t = np.asarray(g["cam_t_m2c"], float)
    image = cv2.imread(str(scene / "gray_xyz" / f"{int(view):06d}.png"))
    mask = cv2.imread(str(scene / "mask_visib_xyz" / f"{int(view):06d}_{instance:06d}.png"),
                      cv2.IMREAD_GRAYSCALE)
    pts, labels = [], []
    for index, spec in enumerate(specs, 1):
        P = point3d(spec, R, t)
        if P[2] <= 0:
            continue
        uv = K @ P
        uv = uv[:2] / uv[2]
        x, y = int(round(uv[0])), int(round(uv[1]))
        visible = 0 <= x < image.shape[1] and 0 <= y < image.shape[0] and mask is not None and mask[y, x] > 0
        pts.append(tuple(uv))
        labels.append((index, (0, 255, 0) if visible else (0, 165, 255)))
    return crop_draw(image, i["bbox_visib"], pts, labels,
                     f"obj_{part:06d} {TITLES[part]} — реальный кадр")


def synthetic_panel(part, specs):
    best = None
    for path in sorted((SYN / "annotations" / "test").glob("*.json")):
        rec = json.loads(path.read_text())
        for obj in rec["objects"]:
            if obj["obj_id"] != part or "keypoints_xyv" not in obj:
                continue
            box = obj["bbox_xywh"]
            score = box[2] * box[3] * obj.get("visible_fraction", 0)
            if best is None or score > best[0]:
                best = (score, path, obj)
    _, path, obj = best
    rec = json.loads(path.read_text())
    image = cv2.imread(str(SYN / rec["image"]))
    xyv = np.asarray(obj["keypoints_xyv"], float)
    pts, labels = [], []
    for index, (x, y, v) in enumerate(xyv, 1):
        if v <= 0:
            continue
        pts.append((x, y))
        labels.append((index, (0, 255, 0) if v == 2 else (0, 165, 255)))
    return crop_draw(image, obj["bbox_xywh"], pts, labels,
                     f"obj_{part:06d} {TITLES[part]} — синтетика")


def main():
    kp = json.loads(KP.read_text(encoding="utf-8"))["objects"]
    rows = []
    for part in PARTS:
        specs = kp[str(part)]["points"]
        left = real_panel(part, specs)
        right = synthetic_panel(part, specs)
        h = max(left.shape[0], right.shape[0])
        pad = lambda im: cv2.copyMakeBorder(im, 0, h - im.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30))
        rows.append(np.hstack([pad(left), pad(right)]))
    width = max(r.shape[1] for r in rows)
    rows = [cv2.copyMakeBorder(r, 0, 0, 0, width - r.shape[1], cv2.BORDER_CONSTANT, value=(30, 30, 30)) for r in rows]
    out = np.vstack(rows)
    out_path = ROOT / "work/eval/keypoints_selected.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), out)
    print("saved", out_path, out.shape)


if __name__ == "__main__":
    main()
