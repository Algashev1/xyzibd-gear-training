"""Evaluate the bushing direct pose regressor on real scene 000005 (reference and detector boxes)."""
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import kp5_real_improved as ev  # noqa: E402
from train_pose_regressor import PoseNet, letterbox  # noqa: E402
from bushing_mask_oracle import tangent_basis  # noqa: E402


def make_input(image, box, K):
    x0, y0, x1, y1 = ev.crop_bounds(box, image.shape)
    crop = image[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    img = letterbox(gray, 224)
    timg = torch.from_numpy(img).float().div(255).sub(.45).div(.25)[None].repeat(3, 1, 1)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    cw, ch = x1 - x0, y1 - y0
    bx, by, bw, bh = box[0], box[1], box[2] - box[0], box[3] - box[1]
    feat = np.array([
        (x0 + cw / 2 - cx) / fx, (y0 + ch / 2 - cy) / fy,
        cw / fx, ch / fy,
        (bx + bw / 2 - x0) / cw - .5, (by + bh / 2 - y0) / ch - .5,
        bw / cw, bh / ch,
    ], np.float32)
    geom = (fx, fy, cx, cy, x0, y0, cw, ch)
    return timg, torch.from_numpy(feat), geom


def main():
    with zipfile.ZipFile(ROOT / "downloads/xyzibd/xyzibd_models.zip") as archive:
        symmetry = json.loads(archive.read("models_eval/models_info.json"))["17"]
    ckpt = torch.load(ROOT / "work/runs/pose_reg/full/best.pt", map_location="cpu", weights_only=False)
    model = PoseNet(pretrained=False)
    model.load_state_dict(ckpt["model"])
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    detector = YOLO(str(ROOT / "work/models_final8/detect_yolo11s_parts15_v2_best.pt"))
    cls = ev.detector_classes(detector)[17]
    scene = ROOT / "work/xyzibd_val/val/000005"
    gt = json.loads((scene / "scene_gt_xyz.json").read_text())
    ginfo = json.loads((scene / "scene_gt_info_xyz.json").read_text())
    cams = json.loads((scene / "scene_camera_xyz.json").read_text())
    manifest = json.load(open(ROOT / "docs/kp5_real_manifest.json"))
    frames = {f[1] for f in manifest["frames"] if f[0] == "000005"}
    rows = {"reference": [], "detector": []}
    with torch.inference_mode():
        for view in sorted(frames, key=int):
            K = np.asarray(cams[view]["cam_K"], float).reshape(3, 3)
            image = cv2.imdecode(np.fromfile(scene / "gray_xyz" / f"{int(view):06d}.png", dtype=np.uint8),
                                 cv2.IMREAD_COLOR)
            targets = [(g, i) for g, i in zip(gt[view], ginfo[view], strict=True)
                       if g["obj_id"] == 17 and i["visib_fract"] >= 0.1]
            gt_boxes = np.array([i["bbox_visib"] for _, i in targets], float).reshape(-1, 4)
            if not len(gt_boxes):
                continue
            gt_boxes[:, 2:] += gt_boxes[:, :2]
            pred = detector.predict([image], imgsz=960, conf=0.05, device="0", verbose=False)[0]
            boxes = pred.boxes.xyxy.cpu().numpy()[pred.boxes.cls.cpu().numpy().astype(int) == cls]
            mapping = ev.match_boxes(boxes, gt_boxes)
            for j, (g, meta) in enumerate(targets):
                modes = [("reference", gt_boxes[j])]
                if j in mapping:
                    modes.append(("detector", boxes[mapping[j]]))
                for name, box in modes:
                    timg, feat, geom = make_input(image, box, K)
                    n, uv, z = model(timg[None].to(device), feat[None].to(device))
                    n = n[0].cpu().numpy()
                    uv = uv[0].cpu().numpy()
                    z = float(z[0].cpu().numpy())
                    fx, fy, cx, cy, x0, y0, cw, ch = geom
                    u, v = x0 + uv[0] * cw, y0 + uv[1] * ch
                    C = np.array([(u - cx) / fx * z, (v - cy) / fy * z, z])
                    t = C - 22.35 * n
                    R = np.column_stack(tangent_basis(n) + (n,))
                    rows[name].append(ev.errors((R, t), g, symmetry))
    for name, values in rows.items():
        arr = np.array(values)
        precise = int(np.sum((arr[:, 0] < 5) & (arr[:, 1] < 5)))
        print(f"{name:10s} n={len(arr):4d} precise={precise:3d} trans_med={np.median(arr[:, 0]):.2f} "
              f"rot_med={np.median(arr[:, 1]):.2f} rot_p90={np.percentile(arr[:, 1], 90):.2f}")


if __name__ == "__main__":
    main()
