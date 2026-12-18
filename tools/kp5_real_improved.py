"""Improved KP5 real-frame cascade: weighted LM refinement + gear depth fusion.

Same protocol as docs/kp5_real_evaluate.py (124 frames, 5 scenes, detector and reference boxes),
but the PnP refinement is confidence-weighted and, for the gear, the predicted depth Z_N from the
v4 depth refiner can replace / be fused with the PnP depth.

Example:
  python tools/kp5_real_improved.py --val work/xyzibd_val/val --models-zip downloads/xyzibd/xyzibd_models.zip \
      --keypoints <keypoints.json> --weights work/models_real \
      --depth-weights work/runs/depth/fixed_gv3/best.pt --fuse avg \
      --frames-from docs/kp5_real_manifest.json --out work/eval/kp5_real_v2 --device cpu
"""
import argparse
import csv
import hashlib
import json
import math
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision
from scipy.optimize import least_squares, linear_sum_assignment
from ultralytics import YOLO

PARTS = (2, 4, 8, 16, 17)
WIN = 320
AXIAL_SEEDS = np.vstack((np.eye(3), -np.eye(3), np.random.default_rng(42).normal(size=(8, 3))))


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def detector_classes(model):
    return {int(name.removeprefix("obj_")): index for index, name in model.names.items()}


def crop_bounds(box, shape):
    left, top, right, bottom = box
    px, py = 0.1 * (right - left), 0.1 * (bottom - top)
    h, w = shape[:2]
    return (max(0, int(np.floor(left - px))), max(0, int(np.floor(top - py))),
            min(w, int(np.ceil(right + px))), min(h, int(np.ceil(bottom + py))))


def match_boxes(pred, gt):
    if not len(pred) or not len(gt):
        return {}
    low = np.maximum(pred[:, None, :2], gt[None, :, :2])
    high = np.minimum(pred[:, None, 2:], gt[None, :, 2:])
    intersection = np.prod(np.maximum(high - low, 0), axis=2)
    union = (np.prod(pred[:, 2:] - pred[:, :2], axis=1)[:, None]
             + np.prod(gt[:, 2:] - gt[:, :2], axis=1)[None, :] - intersection)
    iou = intersection / np.maximum(union, 1)
    rows, cols = linear_sum_assignment(np.where(iou >= 0.5, -1.0 - iou / (len(pred) + len(gt)), 0))
    return {j: i for i, j in zip(rows, cols) if iou[i, j] >= 0.5}


def refine_weighted(points, xy, camera, rvec, tvec, weights):
    def residuals(params):
        rv = params[:3].reshape(3, 1)
        tv = params[3:].reshape(3, 1)
        projected, _ = cv2.projectPoints(points, rv, tv, camera, None)
        return ((projected.reshape(-1, 2) - xy) * np.sqrt(weights)[:, None]).ravel()

    start = np.concatenate([rvec.reshape(3), tvec.reshape(3)])
    fit = least_squares(residuals, start, method="lm", ftol=1e-9, xtol=1e-9, gtol=1e-9, max_nfev=500)
    return fit.x[:3].reshape(3, 1), fit.x[3:].reshape(3, 1)


def solve_pnp(points, xy, camera, weights=None, reproj=3.0):
    cv2.setRNGSeed(42)
    ok, rvec, tvec, inlier = cv2.solvePnPRansac(
        points, xy, camera, None, iterationsCount=300, reprojectionError=reproj,
        confidence=0.995, flags=cv2.SOLVEPNP_EPNP)
    if not ok or inlier is None or len(inlier) < 4:
        return None
    indices = inlier.ravel()
    if weights is not None and len(indices) >= 6:
        rvec, tvec = refine_weighted(points[indices], xy[indices], camera, rvec, tvec,
                                     np.clip(weights[indices], 1e-3, None))
    else:
        rvec, tvec = cv2.solvePnPRefineLM(points[indices], xy[indices], camera, None, rvec, tvec)
    rotation = cv2.Rodrigues(rvec)[0]
    translation = tvec.ravel()
    if not np.isfinite(translation).all() or np.any((points @ rotation.T + translation)[:, 2] <= 0):
        return None
    return rotation, translation, indices


def solve_axial(spec, xy, camera, diameter):
    contour = [p.get("contour") for p in spec]
    heights = np.array([c["center"][2] if c else p["xyz"][2] for c, p in zip(contour, spec)])
    radii = np.array([c["side"] * c["radius"] if c else 0 for c in contour])
    pixel_span = np.linalg.norm(xy[:, None] - xy[None, :], axis=2).max()
    depth = camera[0, 0] * diameter / max(pixel_span, 1.0)
    center_ray = np.linalg.solve(camera, np.r_[xy.mean(axis=0), 1.0])

    def camera_points(q):
        a = q[:3] / max(np.linalg.norm(q[:3]), 1e-10)
        t = q[3:]
        edge = np.cross(a, t)
        edge /= max(np.linalg.norm(edge), 1e-10)
        return t + heights[:, None] * a + radii[:, None] * edge

    def residual(q):
        projected = camera_points(q) @ camera.T
        return (projected[:, :2] / np.maximum(projected[:, 2:], 1) - xy).ravel()

    best = None
    for seed in AXIAL_SEEDS:
        fit = least_squares(residual, np.r_[seed, center_ray * depth],
                            loss="soft_l1", f_scale=3, max_nfev=100)
        if np.all(camera_points(fit.x)[:, 2] > 0) and (best is None or fit.cost < best.cost):
            best = fit
    if best is None:
        return None
    a = best.x[:3] / np.linalg.norm(best.x[:3])
    x = np.cross(np.eye(3)[np.argmin(np.abs(a))], a)
    x /= np.linalg.norm(x)
    return np.column_stack((x, np.cross(a, x), a)), best.x[3:]


def errors(estimate, truth, symmetry):
    rotation, translation = estimate
    true_rotation = np.asarray(truth["cam_R_m2c"]).reshape(3, 3)
    true_translation = np.asarray(truth["cam_t_m2c"]).reshape(3)
    if symmetry.get("symmetries_continuous"):
        axis = np.asarray(symmetry["symmetries_continuous"][0]["axis"], dtype=float)
        axis /= np.linalg.norm(axis)
        cosine = np.dot(rotation @ axis, true_rotation @ axis)
    else:
        rotations = [np.eye(3)] + [np.asarray(s).reshape(4, 4)[:3, :3]
                                   for s in symmetry.get("symmetries_discrete", [])]
        cosine = max((np.trace(rotation.T @ true_rotation @ s) - 1) / 2 for s in rotations)
    return (float(np.linalg.norm(translation - true_translation)),
            float(np.degrees(np.arccos(np.clip(cosine, -1, 1)))),
            float(abs(translation[2] - true_translation[2])))


class DepthNet(nn.Module):
    def __init__(self):
        super().__init__()
        backbone = torchvision.models.resnet18(weights=None)
        backbone.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.head = nn.Sequential(nn.Linear(512 + 7, 256), nn.ReLU(), nn.Linear(256, 1))

    def forward(self, x, f):
        return self.head(torch.cat([self.backbone(x), f], 1)).squeeze(1)


def load_depth(paths):
    nets = []
    for path in paths:
        net = DepthNet()
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        net.load_state_dict(checkpoint["model"])
        net.eval()
        nets.append(net)
    return nets


class BoxDepthNet(nn.Module):
    """Box-mode depth refiner (train_depth_refiner.py): crop letterboxed to 160 + 6 geometric features."""

    def __init__(self):
        super().__init__()
        backbone = torchvision.models.resnet18(weights=None)
        backbone.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.head = nn.Sequential(nn.Linear(512 + 6, 256), nn.ReLU(), nn.Linear(256, 1))

    def forward(self, x, f):
        return self.head(torch.cat([self.backbone(x), f], 1)).squeeze(1)


def load_box_depth(path):
    net = BoxDepthNet()
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    net.load_state_dict(checkpoint["model"])
    net.eval()
    return net


def letterbox(img, size):
    h, w = img.shape
    k = size / max(h, w)
    small = cv2.resize(img, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA)
    out = np.full((size, size), 114, np.uint8)
    y, x = (size - small.shape[0]) // 2, (size - small.shape[1]) // 2
    out[y:y + small.shape[0], x:x + small.shape[1]] = small
    return out


@torch.inference_mode()
def box_depth(net, gray, box, camera, size=160, pad=0.08):
    fx, fy, cx, cy = camera[0, 0], camera[1, 1], camera[0, 2], camera[1, 2]
    bx, by, bw, bh = box
    x0, y0 = max(0, int(np.floor(bx - pad * bw))), max(0, int(np.floor(by - pad * bh)))
    x1, y1 = min(gray.shape[1], int(np.ceil(bx + bw * (1 + pad)))), min(gray.shape[0], int(np.ceil(by + bh * (1 + pad))))
    cw, ch = max(1, x1 - x0), max(1, y1 - y0)
    crop = letterbox(gray[y0:y1, x0:x1], size)
    features = np.array([(x0 + cw / 2 - cx) / fx, (y0 + ch / 2 - cy) / fy, math.sqrt(cw * ch) / fx * 10,
                         (bx + bw / 2 - x0) / cw - .5, (by + bh / 2 - y0) / ch - .5,
                         math.log(bw * bh / (cw * ch))], np.float32)
    r = net(torch.from_numpy(crop).float().div(255).sub(.45).div(.25)[None],
            torch.from_numpy(features)[None]).item()
    return fx * math.exp(r) / math.sqrt(cw * ch)


def window(gray, wx, wy):
    h, w = gray.shape
    out = np.full((WIN, WIN), 114, np.uint8)
    xa, ya, xb, yb = max(0, wx), max(0, wy), min(w, wx + WIN), min(h, wy + WIN)
    out[ya - wy:yb - wy, xa - wx:xb - wx] = gray[ya:yb, xa:xb]
    return out


@torch.inference_mode()
def depth_predict(nets, gray, boxes, camera):
    fx, fy, cx, cy = camera[0, 0], camera[1, 1], camera[0, 2], camera[1, 2]
    images, features = [], []
    for b in boxes:
        wx, wy = int(round((b[0] + b[2]) / 2 - WIN / 2)), int(round((b[1] + b[3]) / 2 - WIN / 2))
        bw, bh = b[2] - b[0], b[3] - b[1]
        img = cv2.resize(window(gray, wx, wy), (224, 224), interpolation=cv2.INTER_AREA)
        images.append(torch.from_numpy(img).float().div(255).sub(.45).div(.25)[None])
        features.append(np.array([(wx + WIN / 2 - cx) / fx, (wy + WIN / 2 - cy) / fy, math.log(fx / 1500),
                                  (b[0] + bw / 2 - wx) / WIN - .5, (b[1] + bh / 2 - wy) / WIN - .5,
                                  bw / WIN, bh / WIN], np.float32))
    images, features = torch.stack(images), torch.from_numpy(np.stack(features))
    values = [net(images, features).numpy() for net in nets]
    r = np.mean(values, axis=0)
    return fx * np.exp(r - 1)


def fuse_pose(pose, znet):
    rotation, translation = pose[0], pose[1]
    z = float(znet)
    if not np.isfinite(z) or z <= 0:
        return pose
    depth = translation[2]
    return rotation, translation * (z / depth), pose[2]


def box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return inter / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter, 1e-9)


def pick_detection(result, target_box, offset, mode):
    boxes = result.boxes.xyxy.cpu().numpy()
    if not len(boxes):
        return 0
    if len(boxes) == 1 or mode == "conf":
        return int(result.boxes.conf.argmax())
    target = np.asarray(target_box, float) - np.r_[offset, offset]
    if mode == "center":
        centers = (boxes[:, :2] + boxes[:, 2:]) / 2
        target_center = (target[:2] + target[2:]) / 2
        return int(np.argmin(np.linalg.norm(centers - target_center, axis=1)))
    return int(np.argmax([box_iou(b, target) for b in boxes]))


def infer_poses(models, image, boxes, spec, camera, diameter, args, oid, gray, depth_net, part_depth=None):
    bounds = [crop_bounds(box, image.shape) for box in boxes]
    points = None if any("contour" in p for p in spec) else np.array([p["xyz"] for p in spec])
    estimates = {}
    valid = [(i, box) for i, box in enumerate(bounds) if min(box[2] - box[0], box[3] - box[1]) >= 8]
    refine = oid in args.refine_parts and bool(models)
    model0, imgsz0 = models[0] if models else (None, None)
    for offset in range(0, len(valid), 16):
        batch = valid[offset:offset + 16]
        crops = [image[y0:y1, x0:x1] for _, (x0, y0, x1, y1) in batch]
        per_model = [model.predict(crops, imgsz=imgsz, conf=0.25, device=args.device, verbose=False)
                     for model, imgsz in models]
        states = []
        for position, (index, (x0, y0, _, _)) in enumerate(batch):
            datas = []
            for results in per_model:
                result = results[position]
                if result.keypoints is None or not len(result.keypoints.data):
                    continue
                k = pick_detection(result, boxes[index], np.array([x0, y0], float), args.select)
                data = result.keypoints.data[k].cpu().numpy()
                if len(data) != len(spec):
                    raise ValueError(f"Model has {len(data)} points, registry has {len(spec)}")
                datas.append(data)
            if not datas:
                states.append(None)
                continue
            if len(datas) == 1:
                data = datas[0]
            else:
                stack = np.stack(datas)
                weights = np.clip(stack[:, :, 2], 0, None) ** 2 + 1e-6
                xy = (stack[:, :, :2] * weights[:, :, None]).sum(axis=0) / weights.sum(axis=0)[:, None]
                data = np.column_stack([xy, stack[:, :, 2].mean(axis=0)])
            xy = data[:, :2].astype(float) + [x0, y0]
            keep = np.isfinite(data).all(axis=1) & (data[:, 2] >= args.kp_conf_map.get(oid, args.kp_conf))
            if keep.sum() < 4:
                states.append(None)
                continue
            states.append([index, x0, y0, data, xy, keep])
        if refine:
            for _ in range(args.refine_iterations):
                items = [(n, s) for n, s in enumerate(states) if s is not None]
                if not items:
                    break
                crops2, offsets = [], []
                for n, s in items:
                    kp = s[4][s[5]]
                    new_box = (kp[:, 0].min(), kp[:, 1].min(), kp[:, 0].max(), kp[:, 1].max())
                    nx0, ny0, nx1, ny1 = crop_bounds(new_box, image.shape)
                    crops2.append(image[ny0:ny1, nx0:nx1])
                    offsets.append((n, nx0, ny0, new_box))
                results = model0.predict(crops2, imgsz=imgsz0, conf=0.25, device=args.device, verbose=False)
                for result, (n, nx0, ny0, new_box) in zip(results, offsets, strict=True):
                    if result.keypoints is None or not len(result.keypoints.data):
                        continue
                    k = pick_detection(result, new_box, np.array([nx0, ny0], float), args.select)
                    data2 = result.keypoints.data[k].cpu().numpy()
                    if len(data2) != len(spec):
                        continue
                    xy2 = data2[:, :2].astype(float) + [nx0, ny0]
                    keep2 = np.isfinite(data2).all(axis=1) & (
                        data2[:, 2] >= args.kp_conf_map.get(oid, args.kp_conf))
                    if keep2.sum() < 4:
                        continue
                    states[n] = [states[n][0], nx0, ny0, data2, xy2, keep2]
        for state in states:
            if state is None:
                continue
            index, x0, y0, data, xy, keep = state
            if points is None:
                subset = [p for p, use in zip(spec, keep) if use]
                pose = solve_axial(subset, xy[keep], camera, diameter)
            else:
                pose = solve_pnp(points[keep], xy[keep], camera,
                                 None if args.no_weighted else data[keep, 2], args.reproj)
            if pose is None:
                continue
            if oid == 2 and depth_net is not None and args.fuse != "none":
                znet = depth_predict(depth_net, gray, [boxes[index]], camera)[0]
                if args.fuse == "znet":
                    pose = fuse_pose(pose, znet + args.fuse_bias)
                else:
                    blend = args.fuse_weight * pose[1][2] + (1 - args.fuse_weight) * (znet + args.fuse_bias)
                    pose = fuse_pose(pose, blend)
            elif part_depth is not None and oid in part_depth and args.part_fuse != "none":
                znet = box_depth(part_depth[oid], gray, boxes[index], camera)
                if args.part_fuse == "znet":
                    pose = fuse_pose(pose, znet + args.part_fuse_bias)
                else:
                    blend = args.part_fuse_weight * pose[1][2] + (1 - args.part_fuse_weight) * (znet + args.part_fuse_bias)
                    pose = fuse_pose(pose, blend)
            estimates[index] = (pose[0], pose[1])
    return estimates


def summarize(rows, box_counts, frame_counts):
    summary = []
    for oid in PARTS:
        for mode in ("detector", "reference"):
            group = [r for r in rows if r["obj_id"] == oid and r["mode"] == mode]
            errors_found = np.array([r["errors"] for r in group if r["errors"] is not None]).reshape(-1, 3)
            matched = sum(r["matched"] for r in group)
            precise = int(np.sum((errors_found[:, 0] < 5) & (errors_found[:, 1] < 5))) if len(errors_found) else 0
            medians = np.median(errors_found, axis=0).tolist() if len(errors_found) else [None] * 3
            summary.append(dict(obj_id=oid, mode=mode, target_frames=frame_counts[oid], gt=len(group),
                                boxes=box_counts[oid, mode], matched=matched, solved=len(errors_found),
                                precise=precise, translation_median_mm=medians[0],
                                rotation_median_deg=medians[1], depth_median_mm=medians[2]))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--models-zip", type=Path, required=True)
    parser.add_argument("--keypoints", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frames-from", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--det-imgsz", type=int, default=512)
    parser.add_argument("--det-imgsz-map", default="", help="per-class detector input size, e.g. 2=960,4=960,16=960")
    parser.add_argument("--det-conf", type=float, default=0.25)
    parser.add_argument("--conf-map", default="", help="per-class detector thresholds, e.g. 16=0.05,17=0.05")
    parser.add_argument("--kp-imgsz", type=int, default=256)
    parser.add_argument("--kp-imgsz-map", default="", help="per-class keypoint input size, e.g. 4=320")
    parser.add_argument("--kp-conf-map", default="", help="per-class keypoint confidence, e.g. 17=0.5")
    parser.add_argument("--ensemble-map", default="",
                        help="extra keypoint models for a class, e.g. 4=weights.pt@256,8=weights.pt@320")
    parser.add_argument("--refine-map", default="",
                        help="classes whose crop is re-cut from the first-pass keypoint bbox, e.g. 16=1")
    parser.add_argument("--refine-iterations", type=int, default=1,
                        help="number of batched keypoint-bbox re-crop iterations")
    parser.add_argument("--weights2", type=Path, help="second detector directory (detect_*.pt + kp5/)")
    parser.add_argument("--det2-imgsz", type=int, default=512)
    parser.add_argument("--classes2", type=int, nargs="*", default=[], help="part ids that use the second detector")
    parser.add_argument("--extra-det", nargs="*", default=[], help="class-specific detectors as oid=weights.pt@imgsz")
    parser.add_argument("--det-augment", action="store_true", help="test-time augmentation for the detector")
    parser.add_argument("--fuse-weight", type=float, default=0.5, help="weight of Z_P in average fusion")
    parser.add_argument("--select", choices=("conf", "center", "iou"), default="iou",
                        help="how to pick the pose detection inside a crop")
    parser.add_argument("--scenes", nargs="*", help="restrict to these scene folders")
    parser.add_argument("--kp-conf", type=float, default=0.20)
    parser.add_argument("--reproj", type=float, default=3.0, help="RANSAC reprojection threshold, px")
    parser.add_argument("--limit-per-scene", type=int)
    parser.add_argument("--depth-weights", type=Path, nargs="+", help="depth v4 checkpoints (fixed mode)")
    parser.add_argument("--part-depth", type=Path, help="directory with per-part box-mode depth models obj_XXXXXX/best.pt")
    parser.add_argument("--part-fuse", choices=("none", "znet", "avg"), default="znet")
    parser.add_argument("--part-fuse-weight", type=float, default=0.5)
    parser.add_argument("--part-fuse-bias", type=float, default=0.0)
    parser.add_argument("--fuse", choices=("none", "znet", "avg"), default="none")
    parser.add_argument("--fuse-bias", type=float, default=0.0)
    parser.add_argument("--no-weighted", action="store_true", help="disable confidence-weighted LM")
    args = parser.parse_args()
    if args.frames_from and args.limit_per_scene is not None:
        parser.error("--frames-from and --limit-per-scene are mutually exclusive")
    requested_frames = ({(scene, str(int(view))) for scene, view in load_json(args.frames_from)["frames"]}
                        if args.frames_from else None)
    cv2.setNumThreads(1)
    torch.set_num_threads(args.threads)
    specs = load_json(args.keypoints)["objects"]
    with zipfile.ZipFile(args.models_zip) as archive:
        model_info = json.loads(archive.read("models_eval/models_info.json"))
    detector_path = args.weights / "detect_yolo11s_parts15_v2_best.pt"
    detector = YOLO(detector_path)
    detector2 = (YOLO(args.weights2 / "detect_yolo11s_parts15_v2_best.pt")
                 if args.weights2 is not None else None)
    classes2 = set(args.classes2)
    conf_map = {int(pair.split("=")[0]): float(pair.split("=")[1]) for pair in args.conf_map.split(",") if pair}
    args.kp_imgsz_map = {int(pair.split("=")[0]): int(pair.split("=")[1])
                         for pair in args.kp_imgsz_map.split(",") if pair}
    args.kp_conf_map = {int(pair.split("=")[0]): float(pair.split("=")[1])
                        for pair in args.kp_conf_map.split(",") if pair}
    args.refine_parts = {int(pair.split("=")[0]) for pair in args.refine_map.split(",") if pair}
    det_imgsz_map = {int(pair.split("=")[0]): int(pair.split("=")[1])
                     for pair in args.det_imgsz_map.split(",") if pair}
    det_sizes = {det_imgsz_map.get(oid, args.det_imgsz) for oid in PARTS}
    detector_conf = min([args.det_conf, *conf_map.values()]) if conf_map else args.det_conf
    extra_detectors = {}
    extra_paths = []
    for spec in args.extra_det:
        oid_s, rest = spec.split("=", 1)
        path_s, imgsz_s = rest.rsplit("@", 1)
        model = YOLO(path_s)
        oid = int(oid_s)
        class_index = [k for k, v in model.names.items() if v == f"obj_{oid:06d}"][0]
        extra_detectors[oid] = (model, int(imgsz_s), class_index)
        extra_paths.append(Path(path_s))
    classes = detector_classes(detector)
    keypoint_dir = args.weights / "kp5"
    if not keypoint_dir.is_dir():
        keypoint_dir = args.weights
    weights = {oid: keypoint_dir / f"obj_{oid:06d}_y11s_best.pt" for oid in PARTS}
    pose_models = {oid: YOLO(path) for oid, path in weights.items()}
    models_by_part = {oid: [(pose_models[oid], args.kp_imgsz_map.get(oid, args.kp_imgsz))]
                      for oid in PARTS}
    ensemble_paths = []
    for spec in [s for s in args.ensemble_map.split(",") if s]:
        oid_s, rest = spec.split("=", 1)
        path_s, imgsz_s = rest.rsplit("@", 1)
        models_by_part[int(oid_s)].append((YOLO(path_s), int(imgsz_s)))
        ensemble_paths.append(Path(path_s))
    depth_net = load_depth(args.depth_weights) if (args.depth_weights and args.fuse != "none") else None
    part_depth = {}
    if args.part_depth is not None:
        for oid in PARTS:
            path = args.part_depth / f"obj_{oid:06d}" / "best.pt"
            if path.is_file():
                part_depth[oid] = load_box_depth(path)
    rows = []
    frame_counts = dict.fromkeys(PARTS, 0)
    box_counts = {(oid, mode): 0 for oid in PARTS for mode in ("detector", "reference")}
    frame_ids = []
    for folder in sorted(args.val.iterdir()):
        gt_path = folder / "scene_gt_xyz.json"
        if not gt_path.is_file():
            continue
        if args.scenes and folder.name not in args.scenes:
            continue
        ground_truth = load_json(gt_path)
        if not any(row["obj_id"] in PARTS for objects in ground_truth.values() for row in objects):
            continue
        info = load_json(folder / "scene_gt_info_xyz.json")
        cameras = load_json(folder / "scene_camera_xyz.json")
        frames = sorted((folder / "gray_xyz").glob("*.png"))[:args.limit_per_scene]
        for frame in frames:
            view = str(int(frame.stem))
            if requested_frames is not None and (folder.name, view) not in requested_frames:
                continue
            frame_ids.append((folder.name, view))
            camera = np.array(cameras[view]["cam_K"], dtype=float).reshape(3, 3)
            image = cv2.imdecode(np.fromfile(frame, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Cannot read {frame}")
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            boxes_by_size = {
                size: detector.predict(image, imgsz=size, conf=detector_conf, device=args.device,
                                       augment=args.det_augment, verbose=False)[0].boxes
                for size in det_sizes}
            boxes2 = (detector2.predict(image, imgsz=args.det2_imgsz, conf=detector_conf, device=args.device,
                                        verbose=False)[0].boxes
                      if detector2 is not None and classes2 else None)
            extra_boxes = {oid: (model.predict(image, imgsz=imgsz, conf=detector_conf, device=args.device,
                                               verbose=False)[0].boxes, cls)
                           for oid, (model, imgsz, cls) in extra_detectors.items()}
            for oid in PARTS:
                targets = [(index, g, i) for index, (g, i) in enumerate(zip(
                    ground_truth[view], info[view], strict=True))
                           if g["obj_id"] == oid and i["visib_fract"] >= 0.1]
                gt = np.array([i["bbox_visib"] for _, _, i in targets], dtype=float).reshape(-1, 4)
                gt[:, 2:] += gt[:, :2]
                if oid in extra_boxes:
                    source, class_index = extra_boxes[oid]
                elif boxes2 is not None and oid in classes2:
                    source, class_index = boxes2, classes[oid]
                else:
                    source, class_index = boxes_by_size[det_imgsz_map.get(oid, args.det_imgsz)], classes[oid]
                accepted = (source.cls.cpu().numpy().astype(int) == class_index) & (
                    source.conf.cpu().numpy() >= conf_map.get(oid, args.det_conf))
                pred = source.xyxy.cpu().numpy()[accepted]
                box_counts[oid, "detector"] += len(pred)
                if not targets:
                    continue
                box_counts[oid, "reference"] += len(gt)
                frame_counts[oid] += 1
                matched = match_boxes(pred, gt)
                spec = specs[str(oid)]["points"]
                symmetry = model_info[str(oid)]
                for mode, roi, mapping in (("detector", pred, matched),
                                           ("reference", gt, dict(enumerate(range(len(gt)))))):
                    indices = sorted(set(mapping.values()))
                    estimates = infer_poses(models_by_part[oid], image, roi[indices], spec, camera,
                                            symmetry["diameter"], args, oid, gray, depth_net, part_depth)
                    by_index = {indices[i]: pose for i, pose in estimates.items()}
                    for j, (instance_id, truth, meta) in enumerate(targets):
                        pose = by_index.get(mapping.get(j))
                        rows.append(dict(scene=folder.name, image_id=view, instance_id=instance_id,
                                         obj_id=oid, mode=mode, matched=j in mapping,
                                         visibility=meta["visib_fract"],
                                         errors=None if pose is None else errors(pose, truth, symmetry)))
            print(f"{folder.name}/{frame.stem} complete", flush=True)
    if requested_frames is not None and requested_frames != set(frame_ids):
        missing = sorted(requested_frames - set(frame_ids))
        raise ValueError(f"Missing requested XYZ-IBD frames: {missing}")
    args.out.mkdir(parents=True, exist_ok=True)
    summary = summarize(rows, box_counts, frame_counts)
    provenance = {}
    depth_paths = list(args.depth_weights or [])
    extra = [args.weights2 / "detect_yolo11s_parts15_v2_best.pt"] if args.weights2 is not None else []
    part_depth_paths = list(part_depth.keys()) and [args.part_depth / f"obj_{oid:06d}" / "best.pt" for oid in part_depth]
    for path in [detector_path, *extra, *extra_paths, *weights.values(), args.keypoints, *depth_paths,
                 *(part_depth_paths or []), *ensemble_paths]:
        if path is not None:
            with path.open("rb") as file:
                provenance[path.name] = hashlib.file_digest(file, "sha256").hexdigest()
    report = dict(frames=frame_ids, mode_settings=dict(detector_confidence=0.25, match_iou=0.5,
                  keypoint_confidence=0.20, min_visibility=0.1, roi_padding=0.1,
                  weighted_lm=not args.no_weighted, fuse=args.fuse, fuse_bias=args.fuse_bias),
                  sha256=provenance, summary=summary)
    (args.out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (args.out / "observations.csv").open("w", newline="", encoding="utf-8") as file:
        fields = ["scene", "image_id", "instance_id", "obj_id", "mode", "matched", "visibility",
                  "translation_mm", "rotation_deg", "depth_mm"]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            values = row.pop("errors") or (None,) * 3
            writer.writerow(dict(row, **dict(zip(fields[-3:], values))))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
