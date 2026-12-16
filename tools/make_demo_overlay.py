"""Render a qualitative overlay: detector boxes, predicted keypoints and PnP-projected CAD points on a real frame."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
KP = json.loads((ROOT / "paper_ko" / "keypoints_3d.json").read_text())["points"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scene", default="000010")
    ap.add_argument("--view", default="000012")
    ap.add_argument("--det", type=Path, default=ROOT / "work/models_detect/detect_yolo11s_parts15_v2_best.pt")
    ap.add_argument("--pose", type=Path, default=ROOT / "work/runs/kp5/obj_000002_y11s/weights/best.pt")
    ap.add_argument("--out", type=Path, default=ROOT / "work/eval/demo_real_gear.png")
    ap.add_argument("--device", default="0")
    a = ap.parse_args()
    scene = ROOT / "work/xyzibd_val/val" / a.scene
    frame = scene / "gray_xyz" / f"{int(a.view):06d}.png"
    K = np.array(json.loads((scene / "scene_camera_xyz.json").read_text())[str(int(a.view))]["cam_K"], float).reshape(3, 3)
    image = cv2.imread(str(frame))
    det = YOLO(str(a.det))
    pose = YOLO(str(a.pose))
    cls = [k for k, v in det.names.items() if v == "obj_000002"][0]
    boxes = det.predict(image, imgsz=512, conf=0.8, device=a.device, verbose=False)[0].boxes
    keep = boxes.cls.cpu().numpy() == cls
    xyxy = boxes.xyxy.cpu().numpy()[keep]
    conf = boxes.conf.cpu().numpy()[keep]
    order = np.argsort(-conf)
    P = np.asarray(KP, float)
    for rank, i in enumerate(order[:6]):
        b = xyxy[i]
        pad = .08 * (b[2:] - b[:2])
        x0, y0 = np.maximum(0, np.floor(b[:2] - pad)).astype(int)
        x1, y1 = np.minimum(image.shape[1::-1], np.ceil(b[2:] + pad)).astype(int)
        crop = image[y0:y1, x0:x1]
        r = pose.predict(crop, imgsz=256, conf=0.25, device=a.device, verbose=False)[0]
        cv2.rectangle(image, (x0, y0), (x1, y1), (255, 140, 0), 2)
        cv2.putText(image, f"gear {conf[i]:.2f}", (x0, max(12, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 140, 0), 1, cv2.LINE_AA)
        if r.keypoints is None or not len(r.keypoints.data):
            continue
        k = int(r.boxes.conf.argmax())
        kp = r.keypoints.data[k].cpu().numpy()
        xy = kp[:, :2] + [x0, y0]
        for (x, y), c in zip(xy, kp[:, 2], strict=True):
            color = (0, 255, 0) if c >= .5 else (0, 220, 255) if c >= .2 else (0, 0, 255)
            cv2.circle(image, (int(round(x)), int(round(y))), 3, color, -1, cv2.LINE_AA)
        use = kp[:, 2] >= .2
        if use.sum() >= 6:
            cv2.setRNGSeed(42)
            ok, rv, tv, _ = cv2.solvePnPRansac(P[use], xy[use], K, None, iterationsCount=300,
                                               reprojectionError=3., confidence=.995, flags=cv2.SOLVEPNP_EPNP)
            if ok:
                rv, tv = cv2.solvePnPRefineLM(P[use], xy[use], K, None, rv, tv)
                proj = cv2.projectPoints(P, rv, tv, K, None)[0].reshape(-1, 2)
                for p in proj:
                    cv2.drawMarker(image, tuple(np.rint(p).astype(int)), (255, 0, 255), cv2.MARKER_CROSS, 8, 1)
                cv2.putText(image, f"PnP z={tv.ravel()[2]:.0f} mm", (x0, min(image.shape[0] - 6, y1 + 14)),
                            cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 0, 255), 1, cv2.LINE_AA)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(a.out), image)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
