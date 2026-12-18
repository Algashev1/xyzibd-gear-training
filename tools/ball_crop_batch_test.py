"""Batched test of two-pass crop refinement for the ball stud (mirrors the evaluator's batching)."""
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import kp5_real_improved as ev  # noqa: E402


def predict_batch(model, image, boxes, spec, K, diameter, conf=0.25):
    estimates = {}
    valid = [(i, b) for i, b in enumerate(boxes) if min(b[2] - b[0], b[3] - b[1]) >= 8]
    for off in range(0, len(valid), 16):
        batch = valid[off:off + 16]
        crops, offsets = [], []
        for i, b in batch:
            x0, y0, x1, y1 = ev.crop_bounds(b, image.shape)
            crops.append(image[y0:y1, x0:x1])
            offsets.append((x0, y0))
        results = model.predict(crops, imgsz=256, conf=conf, device="0", verbose=False)
        for (i, b), (x0, y0), result in zip(batch, offsets, results, strict=True):
            if result.keypoints is None or not len(result.keypoints.data):
                continue
            k = ev.pick_detection(result, b, np.array([x0, y0], float), "iou")
            data = result.keypoints.data[k].cpu().numpy()
            xy = data[:, :2].astype(float) + [x0, y0]
            keep = np.isfinite(data).all(axis=1) & (data[:, 2] >= 0.2)
            if keep.sum() < 4:
                continue
            subset = [p for p, use in zip(spec, keep) if use]
            pose = ev.solve_axial(subset, xy[keep], K, diameter)
            if pose is not None:
                estimates[i] = (pose, data, xy, keep, result, k, x0, y0)
    return estimates


def main():
    with zipfile.ZipFile(ROOT / "downloads/xyzibd/xyzibd_models.zip") as archive:
        info = json.loads(archive.read("models_eval/models_info.json"))
    symmetry = info["16"]
    diameter = symmetry["diameter"]
    spec = json.loads((ROOT / ".tmp/assets/xyzibd-kp5-v1__xyzibd-kp5-v1-metadata/xyzibd_kp5/keypoints.json")
                      .read_text(encoding="utf-8"))["objects"]["16"]["points"]
    model = YOLO(str(ROOT / "work/models_final6/kp5/obj_000016_y11s_best.pt"))
    detector = YOLO(str(ROOT / "work/models_final6/detect_yolo11s_parts15_v2_best.pt"))
    cls = ev.detector_classes(detector)[16]
    manifest = json.load(open(ROOT / "work/eval/manifest_ball.json"))
    frames = {f[1] for f in manifest["frames"] if f[0] == "000000"}
    scene = ROOT / "work/xyzibd_val/val/000000"
    gt = json.loads((scene / "scene_gt_xyz.json").read_text())
    ginfo = json.loads((scene / "scene_gt_info_xyz.json").read_text())
    cams = json.loads((scene / "scene_camera_xyz.json").read_text())
    rows = {name: [] for name in ("base", "kpbbox", "posebox", "kpbbox2")}
    for view in sorted(frames, key=int):
        K = np.asarray(cams[view]["cam_K"], float).reshape(3, 3)
        image = cv2.imdecode(np.fromfile(scene / "gray_xyz" / f"{int(view):06d}.png", dtype=np.uint8),
                             cv2.IMREAD_COLOR)
        targets = [(g, i) for g, i in zip(gt[view], ginfo[view], strict=True)
                   if g["obj_id"] == 16 and i["visib_fract"] >= 0.1]
        gt_boxes = np.array([i["bbox_visib"] for _, i in targets], float).reshape(-1, 4)
        gt_boxes[:, 2:] += gt_boxes[:, :2]
        pred = detector.predict([image], imgsz=1024, conf=0.05, device="0", verbose=False)[0]
        boxes = pred.boxes.xyxy.cpu().numpy()[pred.boxes.cls.cpu().numpy().astype(int) == cls]
        mapping = ev.match_boxes(boxes, gt_boxes)
        indices = sorted(set(mapping.values()))
        roi = boxes[indices]
        base = predict_batch(model, image, roi, spec, K, diameter)
        kp_items, pose_items = [], []
        for gj, pi in mapping.items():
            if pi not in base:
                continue
            pose, data, xy, keep, result, k, x0, y0 = base[pi]
            truth = targets[gj][0]
            rows["base"].append(ev.errors(pose, truth, symmetry))
            kp = xy[keep]
            kp_items.append((pi, truth, np.array([kp[:, 0].min(), kp[:, 1].min(),
                                                  kp[:, 0].max(), kp[:, 1].max()])))
            pose_items.append((pi, truth, result.boxes.xyxy[k].cpu().numpy() + [x0, y0, x0, y0]))
        for name, items in (("kpbbox", kp_items), ("posebox", pose_items)):
            est = predict_batch(model, image, [b for _, _, b in items], spec, K, diameter)
            for n, (pi, truth, _) in enumerate(items):
                if n in est:
                    rows[name].append(ev.errors(est[n][0], truth, symmetry))
        # second iteration: re-cut around the second-pass keypoints
        second = predict_batch(model, image, [b for _, _, b in kp_items], spec, K, diameter)
        kp2_items = []
        for n, (pi, truth, _) in enumerate(kp_items):
            if n not in second:
                continue
            xy2, keep2 = second[n][2], second[n][3]
            kp2 = xy2[keep2]
            kp2_items.append((pi, truth, np.array([kp2[:, 0].min(), kp2[:, 1].min(),
                                                   kp2[:, 0].max(), kp2[:, 1].max()])))
        third = predict_batch(model, image, [b for _, _, b in kp2_items], spec, K, diameter)
        for n, (pi, truth, _) in enumerate(kp2_items):
            if n in third:
                rows["kpbbox2"].append(ev.errors(third[n][0], truth, symmetry))
    for name, values in rows.items():
        if not values:
            print(name, "none")
            continue
        arr = np.array(values)
        precise = int(np.sum((arr[:, 0] < 5) & (arr[:, 1] < 5)))
        print(f"{name:9s} n={len(arr):4d} precise={precise:3d} trans_med={np.median(arr[:, 0]):.2f} "
              f"rot_med={np.median(arr[:, 1]):.2f}")


if __name__ == "__main__":
    main()
