"""Test two-pass crop refinement for the ball stud (obj_000016) on the KP5 manifest frames."""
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


def predict_pose(model, image, box, spec, K, diameter):
    x0, y0, x1, y1 = ev.crop_bounds(box, image.shape)
    crop = image[y0:y1, x0:x1]
    result = model.predict([crop], imgsz=256, conf=0.25, device="0", verbose=False)[0]
    if result.keypoints is None or not len(result.keypoints.data):
        return None, None
    pick = ev.pick_detection(result, box, np.array([x0, y0], float), "iou")
    data = result.keypoints.data[pick].cpu().numpy()
    xy = data[:, :2].astype(float) + [x0, y0]
    keep = np.isfinite(data).all(axis=1) & (data[:, 2] >= 0.2)
    if keep.sum() < 4:
        return None, None
    subset = [p for p, use in zip(spec, keep) if use]
    pose = ev.solve_axial(subset, xy[keep], K, diameter)
    return pose, (result, x0, y0, data, xy, keep, pick)


def main():
    with zipfile.ZipFile(ROOT / "downloads/xyzibd/xyzibd_models.zip") as archive:
        info = json.loads(archive.read("models_eval/models_info.json"))
    symmetry = info["16"]
    diameter = symmetry["diameter"]
    spec = json.loads((ROOT / ".tmp/assets/xyzibd-kp5-v1__xyzibd-kp5-v1-metadata/xyzibd_kp5/keypoints.json")
                      .read_text(encoding="utf-8"))["objects"]["16"]["points"]
    pose_model = YOLO(str(ROOT / "work/models_final6/kp5/obj_000016_y11s_best.pt"))
    detector = YOLO(str(ROOT / "work/models_final6/detect_yolo11s_parts15_v2_best.pt"))
    cls = ev.detector_classes(detector)[16]
    manifest = json.load(open(ROOT / "work/eval/manifest_ball.json"))
    frames = {f[1] for f in manifest["frames"] if f[0] == "000000"}
    scene = ROOT / "work/xyzibd_val/val/000000"
    gt = json.loads((scene / "scene_gt_xyz.json").read_text())
    ginfo = json.loads((scene / "scene_gt_info_xyz.json").read_text())
    cams = json.loads((scene / "scene_camera_xyz.json").read_text())
    names = ("baseline", "kpbbox", "posebox", "kpbbox_shift", "posebox_shift")
    rows = {name: [] for name in names}
    for view in sorted(frames, key=int):
        K = np.asarray(cams[view]["cam_K"], float).reshape(3, 3)
        image = cv2.imdecode(np.fromfile(scene / "gray_xyz" / f"{int(view):06d}.png", dtype=np.uint8),
                             cv2.IMREAD_COLOR)
        target = [i["bbox_visib"] for g, i in zip(gt[view], ginfo[view], strict=True)
                  if g["obj_id"] == 16 and i["visib_fract"] >= 0.1]
        gt_boxes = np.array([i["bbox_visib"] for g, i in zip(gt[view], ginfo[view], strict=True)
                             if g["obj_id"] == 16 and i["visib_fract"] >= 0.1], float).reshape(-1, 4)
        if not len(gt_boxes):
            continue
        gt_boxes[:, 2:] += gt_boxes[:, :2]
        pred = detector.predict([image], imgsz=1024, conf=0.05, device="0", verbose=False)[0]
        boxes = pred.boxes.xyxy.cpu().numpy()
        classes = pred.boxes.cls.cpu().numpy().astype(int)
        boxes = boxes[classes == cls]
        matched = ev.match_boxes(boxes, gt_boxes)
        truths = [g for g, i in zip(gt[view], ginfo[view], strict=True)
                  if g["obj_id"] == 16 and i["visib_fract"] >= 0.1]
        for gj, pi in matched.items():
            box = boxes[pi]
            truth = truths[gj]
            pose, ctx = predict_pose(pose_model, image, box, spec, K, diameter)
            if pose is None:
                continue
            rows["baseline"].append(ev.errors(pose, truth, symmetry))
            result, x0, y0, data, xy, keep, pick = ctx
            # keypoint bbox -> new crop
            kp = xy[keep]
            kpbox = np.array([kp[:, 0].min(), kp[:, 1].min(), kp[:, 0].max(), kp[:, 1].max()])
            for name, new_box, shift in (("kpbbox", kpbox, 0), ("posebox", None, 0)):
                if name == "posebox":
                    pb = result.boxes.xyxy[pick].cpu().numpy() + [x0, y0, x0, y0]
                    new_box = pb
                pose2, _ = predict_pose(pose_model, image, new_box, spec, K, diameter)
                if pose2 is not None:
                    rows[name].append(ev.errors(pose2, truth, symmetry))
                # shifted variant: same box shifted by 8% of its size in a random-but-fixed direction
                if shift == 0:
                    w, h = new_box[2] - new_box[0], new_box[3] - new_box[1]
                    shifted = new_box + [0.08 * w, -0.08 * h, 0.08 * w, -0.08 * h]
                    pose3, _ = predict_pose(pose_model, image, shifted, spec, K, diameter)
                    if pose3 is not None:
                        rows[name + "_shift"].append(ev.errors(pose3, truth, symmetry))
    for name, values in rows.items():
        if not values:
            print(name, "no poses")
            continue
        arr = np.array(values)
        precise = int(np.sum((arr[:, 0] < 5) & (arr[:, 1] < 5)))
        print(f"{name:14s} n={len(arr):4d} precise={precise:3d} trans_med={np.median(arr[:, 0]):.2f} "
              f"rot_med={np.median(arr[:, 1]):.2f}")


if __name__ == "__main__":
    main()
