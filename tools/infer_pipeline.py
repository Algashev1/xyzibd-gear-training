"""End-to-end inference: detector -> per-class keypoint model -> PnP pose for all five KP5 parts.

Example:
  python tools/infer_pipeline.py --image work/xyzibd_val/val/000010/gray_xyz/000000.png \
      --camera work/xyzibd_val/val/000010/scene_camera_xyz.json --view 0 \
      --models work/models_real --out work/eval/pipeline_scene10.json \
      --overlay work/eval/pipeline_scene10.png
"""
import argparse
import importlib.util
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def load_eval_module():
    spec = importlib.util.spec_from_file_location("kp5_eval", ROOT / "docs/kp5_real_evaluate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def camera_matrix(path, view):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    entry = data[view] if isinstance(data, dict) and view is not None else data
    if isinstance(entry, dict):
        entry = entry.get("cam_K", entry)
    return np.asarray(entry, float).reshape(3, 3)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--camera", type=Path, required=True)
    ap.add_argument("--view", default=None, help="frame id inside a BOP scene camera json")
    ap.add_argument("--models", type=Path, default=ROOT / "work/models_real")
    ap.add_argument("--keypoints", type=Path,
                    default=ROOT / ".tmp/assets/xyzibd-kp5-v1__xyzibd-kp5-v1-metadata/xyzibd_kp5/keypoints.json")
    ap.add_argument("--models-zip", type=Path, default=ROOT / "downloads/xyzibd/xyzibd_models.zip")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--det-imgsz", type=int, default=512)
    ap.add_argument("--kp-conf", type=float, default=0.20)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--overlay", type=Path, default=None)
    a = ap.parse_args()

    ev = load_eval_module()
    specs = json.loads(a.keypoints.read_text(encoding="utf-8"))["objects"]
    with zipfile.ZipFile(a.models_zip) as archive:
        model_info = json.loads(archive.read("models_eval/models_info.json"))
    det = YOLO(str(a.models / "detect_yolo11s_parts15_v2_best.pt"))
    classes = ev.detector_classes(det)
    image = cv2.imread(str(a.image))
    K = camera_matrix(a.camera, a.view)
    boxes = det.predict(image, imgsz=a.det_imgsz, conf=a.conf, device=a.device, verbose=False)[0].boxes
    cls = boxes.cls.cpu().numpy().astype(int)
    xyxy = boxes.xyxy.cpu().numpy()
    scores = boxes.conf.cpu().numpy()
    result = []
    canvas = image.copy()
    for oid_s, spec in sorted(specs.items(), key=lambda kv: int(kv[0])):
        oid = int(oid_s)
        weight = a.models / "kp5" / f"obj_{oid:06d}_y11s_best.pt"
        if oid not in classes or not weight.is_file():
            continue
        accepted = np.flatnonzero(cls == classes[oid])
        if not len(accepted):
            continue
        pose_model = YOLO(str(weight))
        bounds = [ev.crop_bounds(xyxy[i], image.shape) for i in accepted]
        points = None if any("contour" in p for p in spec["points"]) else np.array([p["xyz"] for p in spec["points"]])
        for start in range(0, len(bounds), 16):
            chunk = [(accepted[j], bounds[j]) for j in range(start, min(len(bounds), start + 16))]
            crops = [image[y0:y1, x0:x1] for _, (x0, y0, x1, y1) in chunk]
            preds = pose_model.predict(crops, imgsz=256, conf=.25, device=a.device, verbose=False)
            for (index, (x0, y0, x1, y1)), pred in zip(chunk, preds, strict=True):
                if pred.keypoints is None or not len(pred.keypoints.data):
                    continue
                k = int(pred.boxes.conf.argmax())
                data = pred.keypoints.data[k].cpu().numpy()
                keep = np.isfinite(data).all(axis=1) & (data[:, 2] >= a.kp_conf)
                if keep.sum() < 4:
                    continue
                xy = data[:, :2] + [x0, y0]
                if points is None:
                    subset = [p for p, use in zip(spec["points"], keep) if use]
                    pose = ev.solve_axial(subset, xy[keep], K, model_info[str(oid)]["diameter"])
                else:
                    pose = ev.solve_pnp(points[keep], xy[keep], K)
                if pose is None:
                    continue
                R, t = pose
                cv2.rectangle(canvas, (x0, y0), (x1, y1), (255, 140, 0), 2)
                for (px, py), c in zip(xy, data[:, 2], strict=True):
                    color = (0, 255, 0) if c >= .5 else (0, 220, 255) if c >= .2 else (0, 0, 255)
                    cv2.circle(canvas, (int(px), int(py)), 3, color, -1, cv2.LINE_AA)
                label = f"{oid_s} z={t[2]:.0f}mm"
                cv2.putText(canvas, label, (x0, max(12, y0 - 5)), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 140, 0), 1, cv2.LINE_AA)
                result.append(dict(obj_id=oid, score=float(scores[index]), bbox=xyxy[index].tolist(),
                                   R=R.tolist(), t_mm=t.tolist(), keypoints_xyv=data.tolist()))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(image=str(a.image), objects=result), indent=1), encoding="utf-8")
    if a.overlay:
        a.overlay.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(a.overlay), canvas)
    print(f"{len(result)} poses -> {a.out}")


if __name__ == "__main__":
    main()
