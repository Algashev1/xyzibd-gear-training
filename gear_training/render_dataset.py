"""Generate labeled grayscale tray scenes and instance crops from the XYZ-IBD gear CAD."""
import argparse
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numba import njit
import yaml

from .assets import ROOT, checksum, ensure_asset

DEFAULT = ROOT / "datasets/gear"
POINTS = ROOT / "assets/keypoints_3d.json"
SCENE_SPLITS = ("train", "val", "test")
CLASS = "obj_000002"


@dataclass
class Gear:
    vertices: np.ndarray
    faces: np.ndarray
    normals: np.ndarray
    points: np.ndarray


def load_gear(models_zip):
    import zipfile

    with zipfile.ZipFile(models_zip) as archive:
        lines = archive.read(f"models/{CLASS}.ply").decode("ascii").splitlines()
    count = int(next(line.split()[-1] for line in lines if line.startswith("element vertex ")))
    begin = lines.index("end_header") + 1
    vertices = np.array([list(map(float, row.split()[:3])) for row in lines[begin:begin + count]])
    faces = np.array([list(map(int, row.split()[1:4])) for row in lines[begin + count:] if row])
    triangles = vertices[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    points = np.array(json.loads(POINTS.read_text(encoding="utf-8"))["points"])
    return Gear(vertices, faces, normals, points)


@njit(cache=True, nogil=True)
def rasterize(uv, z, faces, colors, width, height, left, top):
    """Rasterize a screen-space patch with perspective-correct depth."""
    depths = np.full((height, width), np.inf, dtype=np.float32)
    pixels = np.zeros((height, width), dtype=np.uint8)
    for face_id in range(len(faces)):
        a, b, c = faces[face_id]
        ax, ay = uv[a, 0] - left, uv[a, 1] - top
        bx, by = uv[b, 0] - left, uv[b, 1] - top
        cx, cy = uv[c, 0] - left, uv[c, 1] - top
        det = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(det) < 1e-10:
            continue
        x0 = max(0, int(np.floor(min(ax, bx, cx))))
        x1 = min(width - 1, int(np.ceil(max(ax, bx, cx))))
        y0 = max(0, int(np.floor(min(ay, by, cy))))
        y1 = min(height - 1, int(np.ceil(max(ay, by, cy))))
        inverse_a, inverse_b, inverse_c = 1. / z[a], 1. / z[b], 1. / z[c]
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                u = ((by - cy) * (x - cx) + (cx - bx) * (y - cy)) / det
                v = ((cy - ay) * (x - cx) + (ax - cx) * (y - cy)) / det
                w = 1. - u - v
                if min(u, v, w) < -1e-8:
                    continue
                distance = 1. / (u * inverse_a + v * inverse_b + w * inverse_c)
                if distance < depths[y, x]:
                    depths[y, x] = distance
                    pixels[y, x] = colors[face_id]
    return depths, pixels


@njit(cache=True, nogil=True)
def intercepted(vertices, faces, target):
    """Ray from the camera origin to a landmark, with a small CAD edge tolerance."""
    ox, oy, oz = target
    for a, b, c in faces:
        ax, ay, az = vertices[a]
        bx, by, bz = vertices[b]
        cx, cy, cz = vertices[c]
        ex, ey, ez = bx - ax, by - ay, bz - az
        fx, fy, fz = cx - ax, cy - ay, cz - az
        px, py, pz = oy * fz - oz * fy, oz * fx - ox * fz, ox * fy - oy * fx
        det = ex * px + ey * py + ez * pz
        if abs(det) < 1e-10:
            continue
        u = (-ax * px - ay * py - az * pz) / det
        if u < -1e-7 or u > 1.0000001:
            continue
        qx, qy, qz = -ay * ez + az * ey, -az * ex + ax * ez, -ax * ey + ay * ex
        v = (ox * qx + oy * qy + oz * qz) / det
        if v < -1e-7 or u + v > 1.0000001:
            continue
        distance = (fx * qx + fy * qy + fz * qz) / det
        if 0. < distance < .997:
            return True
    return False


def rotation(axis, radians):
    return cv2.Rodrigues(np.asarray(axis, dtype=float) * radians)[0]


def project(vertices, K):
    projection = vertices @ K.T
    return projection[:, :2] / projection[:, 2:]


def background(rng, width, height, K, rotation_cam, t, tray):
    """Procedural gray tray, with stochastic glare, grain, and floor texture."""
    y, x = np.ogrid[-1.:1.:height * 1j, -1.:1.:width * 1j]
    base = rng.uniform(24, 65) + rng.uniform(-22, 22) * x + rng.uniform(-20, 20) * y
    for _ in range(rng.integers(2, 6)):
        cx, cy = rng.uniform(-1.05, 1.05, 2)
        base += rng.uniform(-8, 25) * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / rng.uniform(.04, .6))
    coarse = cv2.resize(rng.normal(0, 7, (max(height // 21, 2), max(width // 21, 2))).astype(np.float32),
                        (width, height), interpolation=cv2.INTER_CUBIC)
    base += coarse + rng.normal(0, 2, (height, width))
    image = np.clip(base, 0, 255).astype(np.uint8)
    fill = np.zeros_like(image)
    for inset, value in ((-12., rng.integers(77, 158)), (0., rng.integers(105, 199)),
                         (9., rng.integers(39, 95)), (20., rng.integers(54, 118))):
        half_w, half_h = np.asarray(tray) - inset
        corners = np.array([[-half_w, -half_h, 0], [half_w, -half_h, 0],
                            [half_w, half_h, 0], [-half_w, half_h, 0]])
        polygon = np.rint(project(corners @ rotation_cam.T + t, K)).astype(np.int32)
        cv2.fillConvexPoly(fill, polygon, int(value), cv2.LINE_AA)
    keep = fill > 0
    image[keep] = np.clip(.28 * base[keep] + .76 * fill[keep], 0, 255).astype(np.uint8)
    return image


def prepare_scene(rng, model, width, height):
    focal = rng.uniform(1.01, 1.42) * width
    K = np.array([[focal, 0., width / 2 + rng.uniform(-.035, .035) * width],
                  [0., focal, height / 2 + rng.uniform(-.035, .035) * height], [0., 0., 1.]])
    camera = (rotation((0, 0, 1), rng.uniform(-.38, .38))
              @ rotation((1, 0, 0), rng.uniform(-.50, .50))
              @ rotation((0, 1, 0), rng.uniform(-.25, .25)))
    dense = rng.random() < .72
    if dense:
        cols, rows = int(rng.integers(6, 9)), int(rng.integers(4, 7))
        spacing = rng.uniform(51., 65.)
        occupancy = rng.uniform(.85, .99)
    else:
        cols, rows = int(rng.integers(4, 8)), int(rng.integers(3, 6))
        spacing = rng.uniform(62., 83.)
        occupancy = rng.uniform(.64, .99)
    xx, yy = np.meshgrid((np.arange(cols) - (cols - 1) / 2) * spacing,
                         (np.arange(rows) - (rows - 1) / 2) * spacing)
    t_cam = np.r_[rng.uniform(-32, 32, 2), max(cols, rows * 1.26) * spacing * rng.uniform(1.21, 1.72)]
    tray = (cols * spacing / 2 + 23, rows * spacing / 2 + 23)
    light = np.array([rng.uniform(-.7, .7), rng.uniform(-.7, .7), -1.])
    light /= np.linalg.norm(light)
    lobe = rng.uniform(8, 32)
    scene = []
    layout = rng.random(xx.size) < occupancy
    for base_x, base_y in zip(xx.ravel()[layout], yy.ravel()[layout], strict=True):
        yaw = rng.uniform(-np.pi, np.pi)
        side = rng.random()
        if side < .32:
            tilt = rng.normal(0., .17)
        elif side < .87:
            tilt = rng.normal(np.pi / 2, .22)
        else:
            tilt = rng.normal(np.pi, .18)
        orient = rotation((0, 0, 1), yaw) @ rotation((1, 0, 0), tilt)
        elevation = (model.vertices @ orient.T)[:, 2].max() + rng.choice([0., rng.uniform(9., 25.)], p=[.83, .17])
        centre = np.array([base_x, base_y, -elevation])
        centre[:2] += rng.uniform(-.29, .29, 2) * spacing
        R = camera @ orient
        t = camera @ centre + t_cam
        vertices = model.vertices @ R.T + t
        uv = project(vertices, K)
        xy0 = np.maximum(np.floor(uv.min(axis=0)).astype(int), 0)
        xy1 = np.minimum(np.ceil(uv.max(axis=0)).astype(int) + 1, [width, height])
        if min(xy1 - xy0) < 4 or (vertices[:, 2] <= 0).any():
            continue
        normals = model.normals @ R.T
        toward = -t / np.linalg.norm(t)
        halfway = (toward + light) / np.linalg.norm(toward + light)
        diffuse = np.clip(normals @ light, 0., 1.)
        specular = np.clip(normals @ halfway, 0., 1.) ** lobe
        occlusion_shade = np.clip(.5 + .5 * normals[:, 2] * -1, 0, 1)
        face_value = (rng.uniform(24, 67) + rng.uniform(22, 78) * diffuse
                      + rng.uniform(60, 158) * specular + 24. * occlusion_shade)
        face_value += rng.normal(0., 2.2, len(face_value))
        colors = np.clip(face_value, 0, 255).astype(np.uint8)
        scene.append((R, t, vertices, uv, xy0, xy1, colors))
    return scene, K, background(rng, width, height, K, camera, t_cam, tray)


def render_scene(scene, model, image):
    depths = np.full(image.shape, np.inf, dtype=np.float32)
    inst = np.full(image.shape, -1, dtype=np.int16)
    layer = np.zeros_like(image)
    amodal = []
    for index, (_, _, vertices, uv, lo, hi, colors) in enumerate(scene):
        x0, y0 = lo
        x1, y1 = hi
        patch_z, patch_colors = rasterize(uv, vertices[:, 2], model.faces, colors,
                                          x1 - x0, y1 - y0, x0, y0)
        region = np.s_[y0:y1, x0:x1]
        visible = patch_z < depths[region]
        amodal.append(int(np.isfinite(patch_z).sum()))
        depths[region][visible] = patch_z[visible]
        inst[region][visible] = index
        layer[region][visible] = patch_colors[visible]
    objects = inst >= 0
    shadow = cv2.GaussianBlur(objects.astype(np.float32), (0, 0), 4.)
    image = (image * (1 - .28 * shadow)).astype(np.uint8)
    image[objects] = layer[objects]
    return image, inst, amodal


def occlusion_flags(point_camera, projected, scene, faces, width, height):
    result = np.zeros(len(projected), dtype=int)
    for j, (point, (x, y)) in enumerate(zip(point_camera, projected, strict=True)):
        if point[2] <= 0 or not (0 <= x < width and 0 <= y < height):
            continue
        result[j] = 2
        for _, _, vertices, _, lo, hi, _ in scene:
            if lo[0] - 1 <= x < hi[0] + 1 and lo[1] - 1 <= y < hi[1] + 1:
                if intercepted(vertices, faces, point):
                    result[j] = 1
                    break
    return result


def box_fields(box, width, height):
    x, y, w, h = box
    return ((x + w / 2) / width, (y + h / 2) / height, w / width, h / height)


def yolo_row(box, width, height, points=None):
    values = list(box_fields(box, width, height))
    if points is not None:
        values += points.ravel().tolist()
    return "0 " + " ".join(f"{float(value):.7g}" for value in values)


def encode(path, image, quality):
    passed, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not passed:
        raise ValueError(f"Cannot encode {path}")
    path.write_bytes(data.tobytes())


def make_example(index, split, out, model, width, height, seed):
    name = f"gear_{index:06d}"
    destination = out / "annotations" / split / f"{name}.json"
    if destination.exists():
        return json.loads(destination.read_text(encoding="utf-8"))["stats"]
    rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
    scene, K, tray = prepare_scene(rng, model, width, height)
    gray, instance, amodal = render_scene(scene, model, tray)
    metal = instance >= 0
    roughness = cv2.resize(rng.normal(0., rng.uniform(2., 8.), (height // 7 + 1, width // 7 + 1)).astype(np.float32),
                           (width, height), interpolation=cv2.INTER_CUBIC)
    gray[metal] = np.clip(gray[metal] + roughness[metal] + rng.normal(0, 2.2, int(metal.sum())), 0, 255)
    if rng.random() < .72:
        gray = cv2.GaussianBlur(gray, (0, 0), rng.uniform(.31, 1.05))
    camera_noise = rng.normal(0, rng.uniform(.8, 5.0), gray.shape)
    gray = np.clip(gray.astype(np.float32) + camera_noise, 0., 255.).astype(np.uint8)
    quality = int(rng.integers(86, 99))
    labels = []
    objects = []
    stats = Counter(frames=1, roi=0, boxes=0, visible=0, occluded=0, outside=0, roi_six=0)
    for idx, (R, t, _, _, lo, hi, _) in enumerate(scene):
        x0, y0 = lo
        x1, y1 = hi
        local = (instance[y0:y1, x0:x1] == idx).astype(np.uint8)
        x, y, w, h = cv2.boundingRect(local)
        if min(w, h) < 12 or local.sum() / max(1, amodal[idx]) < .1:
            continue
        x, y = x + x0, y + y0
        box = (x, y, w, h)
        labels.append(yolo_row(box, width, height))
        points_camera = model.points @ R.T + t
        uv = project(points_camera, K)
        status = occlusion_flags(points_camera, uv, scene, model.faces, width, height)
        stats.update(boxes=1, visible=int((status == 2).sum()), occluded=int((status == 1).sum()),
                     outside=int((status == 0).sum()))
        # Preserve a small amount of context around the visible detection box.
        pad_x, pad_y = np.ceil(np.array([w, h]) * rng.uniform(.025, .12)).astype(int)
        left, top = max(0, x - pad_x), max(0, y - pad_y)
        right, bottom = min(width, x + w + pad_x), min(height, y + h + pad_y)
        crop_name = f"{name}_{idx:03d}"
        crop = gray[top:bottom, left:right]
        crop_size = np.array([right - left, bottom - top])
        normalized = (uv - [left, top]) / crop_size
        valid = (status == 2) & ((normalized >= 0) & (normalized < 1)).all(axis=1)
        # Choose a repeatable cyclic numbering for stock YOLO. Raw IDs in JSON stay in registry order.
        phase = max(range(8), key=lambda p: np.trace(R @ rotation((0, 0, 1), p * np.pi / 4)))
        ring = (np.arange(8) + phase) % 8
        order = np.r_[ring, ring + 8]
        training = np.column_stack((np.where(valid[:, None], normalized, 0.), 2 * valid))[order]
        roi_box = (x - left, y - top, w, h)
        if not (0 <= training).all() or (training[:, :2] > 1).any():
            raise ValueError(f"Invalid normalized keypoints in {crop_name}")
        encode(out / "pose/images" / split / f"{crop_name}.jpg", crop, quality)
        (out / "pose/labels" / split / f"{crop_name}.txt").write_text(
            yolo_row(roi_box, *crop_size, training) + "\n", encoding="ascii")
        stats.update(roi=1, roi_six=int(valid.sum() >= 6))
        objects.append(dict(instance=idx, class_id=CLASS, bbox_xywh=list(map(int, box)),
                            bbox_amodal_clipped_xywh=list(map(int, np.r_[lo, hi - lo])),
                            visible_fraction=float(local.sum() / amodal[idx]), R=R.tolist(), t_mm=t.tolist(),
                            keypoints_xyv=np.column_stack((uv, status)).round(5).tolist(),
                            crop_image=f"pose/images/{split}/{crop_name}.jpg", crop_xywh=list(map(int, [left, top, *crop_size])),
                            yolo_pose_order=(order + 1).tolist(), pose_supervised=int(valid.sum())))
    encode(out / "detect/images" / split / f"{name}.jpg", gray, quality)
    (out / "detect/labels" / split / f"{name}.txt").write_text("\n".join(labels) + ("\n" if labels else ""), encoding="ascii")
    record = dict(image=f"detect/images/{split}/{name}.jpg", width=width, height=height,
                  scene_id=index, K=K.tolist(), objects=objects, stats=dict(stats))
    pending = destination.with_suffix(".tmp")
    pending.write_text(json.dumps(record, separators=(",", ":")), encoding="utf-8")
    pending.replace(destination)
    return record["stats"]


def initialize(out, configuration):
    out.mkdir(parents=True, exist_ok=True)
    settings = out / "generation.json"
    if settings.exists() and json.loads(settings.read_text()) != configuration:
        raise ValueError("Destination was started with a different configuration")
    settings.write_text(json.dumps(configuration, indent=2), encoding="utf-8")
    for task in ("detect", "pose"):
        for split in SCENE_SPLITS:
            for kind in ("images", "labels"):
                (out / task / kind / split).mkdir(parents=True, exist_ok=True)
        schema = {**{split: f"images/{split}" for split in SCENE_SPLITS}, "names": {0: CLASS}}
        if task == "pose":
            schema["kpt_shape"] = [16, 3]
        (out / task / "data.yaml").write_text(yaml.safe_dump(schema, sort_keys=False), encoding="utf-8")
    for split in SCENE_SPLITS:
        (out / "annotations" / split).mkdir(parents=True, exist_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--models-zip", type=Path, help="Existing XYZ-IBD model archive; otherwise auto-download")
    parser.add_argument("--scenes", type=int, default=3000)
    parser.add_argument("--width", type=int, default=720)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--seed", type=int, default=74191)
    args = parser.parse_args()
    if args.scenes < 10 or min(args.width, args.height) < 128 or args.workers < 1:
        parser.error("Use at least ten scenes, 128x128 pixels and one worker")
    cv2.setNumThreads(1)
    models_zip = args.models_zip or ensure_asset("xyzibd_models.zip")
    gear = load_gear(models_zip)
    out = args.out.resolve()
    config = dict(scenes=args.scenes, width=args.width, height=args.height, seed=args.seed,
                  object_id=CLASS, points_sha256=checksum(POINTS), cad_sha256=checksum(models_zip), format_version=2)
    initialize(out, config)
    (out / "keypoints_3d.json").write_text(json.dumps({"class_id": CLASS, "units": "mm",
        "labels": list(range(1, len(gear.points) + 1)), "points": gear.points.tolist()}, indent=2), encoding="utf-8")

    # Compile the two kernels before concurrent rendering.
    _ = intercepted(gear.vertices, gear.faces[:1], np.array([0., 0., 400.]))
    _ = rasterize(np.zeros((3, 2)), np.ones(3), np.array([[0, 1, 2]]), np.zeros(1, dtype=np.uint8), 1, 1, 0, 0)
    def build(index):
        split = "train" if index < int(.8 * args.scenes) else "val" if index < int(.9 * args.scenes) else "test"
        return split, make_example(index, split, out, gear, args.width, args.height, args.seed)

    totals = {split: Counter() for split in SCENE_SPLITS}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, (split, counts) in enumerate(pool.map(build, range(args.scenes)), 1):
            totals[split].update(counts)
            if i % 50 == 0 or i == args.scenes:
                print(f"{i}/{args.scenes} scenes; {sum(row['roi'] for row in totals.values())} annotated crops", flush=True)
    (out / "summary.json").write_text(json.dumps(totals, indent=2), encoding="utf-8")
    from .tone import apply_profile

    apply_profile(out, args.workers)


if __name__ == "__main__":
    main()
