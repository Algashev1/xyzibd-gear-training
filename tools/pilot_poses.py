"""Produce our pose predictions for the RGB comparison pilot (ours.json)."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
KEYPOINTS = json.loads((ROOT / "paper_ko" / "keypoints_3d.json").read_text(encoding="utf-8"))
OBJECT_POINTS = np.array(KEYPOINTS["points"], dtype=np.float64)


def refine_note(object_points, image_points, weights, k, rvec, tvec):
    """Weighted LM refinement from the dissertation note (scipy least_squares)."""
    from scipy.optimize import least_squares

    def residuals(params):
        rv = params[:3].reshape(3, 1)
        tv = params[3:].reshape(3, 1)
        projected, _ = cv2.projectPoints(object_points, rv, tv, k, np.zeros((4, 1)))
        diff = (projected.reshape(-1, 2) - image_points) * np.sqrt(weights)[:, None]
        return diff.reshape(-1)

    params0 = np.concatenate([rvec.reshape(3), tvec.reshape(3)])
    result = least_squares(residuals, params0, method="lm",
                           ftol=1e-8, xtol=1e-8, gtol=1e-8, max_nfev=700)
    return result.x[:3].reshape(3, 1), result.x[3:].reshape(3, 1)


def solve(frame_dir: Path, bbox, model, imgsz: int, margin: float, conf: float, solver: str = "ransac"):
    image = cv2.imread(str(frame_dir / "image_rgb.png"))
    if image is None:
        return None
    camera = json.loads((frame_dir / "camera_data.json").read_text(encoding="utf-8"))
    k = np.array(camera["K"], dtype=np.float64).reshape(3, 3)
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    x1 = int(max(0, x1 - w * margin))
    y1 = int(max(0, y1 - h * margin))
    x2 = int(min(image.shape[1], x2 + w * margin))
    y2 = int(min(image.shape[0], y2 + h * margin))
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    result = model.predict(crop, imgsz=imgsz, conf=0.25, verbose=False)[0]
    if result.keypoints is None or len(result.keypoints) == 0:
        return None
    points = result.keypoints.xy[0].cpu().numpy()
    scores = result.keypoints.conf[0].cpu().numpy() if result.keypoints.conf is not None else np.ones(len(points))
    keep = scores >= conf
    if keep.sum() < 6:
        return None
    image_points = points[keep] + np.array([x1, y1], dtype=np.float64)
    object_points = OBJECT_POINTS[keep]
    weights = scores[keep].astype(np.float64)
    if solver == "note":
        ok, rvec, tvec = cv2.solvePnP(object_points, image_points, k, np.zeros((4, 1)),
                                      flags=cv2.SOLVEPNP_EPNP)
        if not ok:
            return None
        rvec, tvec = refine_note(object_points, image_points, weights, k, rvec, tvec)
    else:
        ok, rvec, tvec, _inliers = cv2.solvePnPRansac(object_points, image_points, k, np.zeros((4, 1)),
                                                      flags=cv2.SOLVEPNP_EPNP, reprojectionError=5.0,
                                                      iterationsCount=200, confidence=0.99)
        if not ok:
            return None
        rvec, tvec = cv2.solvePnPRefineLM(object_points, image_points, k, np.zeros((4, 1)), rvec, tvec)
    r, _ = cv2.Rodrigues(rvec)
    return {"R": r.tolist(), "t_mm": tvec.reshape(3).tolist(), "points": int(keep.sum())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, default=ROOT / "pose-pilot")
    parser.add_argument("--weights", type=Path, default=ROOT / "models" / "pose_yolo11m_v3scratch_best.pt")
    parser.add_argument("--out", type=Path, default=ROOT / "ours.json")
    parser.add_argument("--imgsz", type=int, default=256)
    parser.add_argument("--margin", type=float, default=0.10)
    parser.add_argument("--conf", type=float, default=0.20)
    parser.add_argument("--solver", choices=("ransac", "note"), default="ransac")
    args = parser.parse_args()

    manifest = json.loads((args.workspace / "manifest.json").read_text(encoding="utf-8"))
    model = YOLO(str(args.weights))
    predictions = {}
    solved = 0
    for frame in manifest["frames"]:
        frame_id = frame["frame_id"]
        bbox = frame["bbox_xyxy"]
        result = solve(args.workspace / "examples" / frame_id, bbox, model, args.imgsz, args.margin,
                       args.conf, args.solver)
        predictions[frame_id] = result
        if result:
            solved += 1
    args.out.write_text(json.dumps(predictions, indent=1), encoding="utf-8")
    print(f"solver {args.solver}: frames {len(predictions)}, solved {solved}, written {args.out}")


if __name__ == "__main__":
    main()
