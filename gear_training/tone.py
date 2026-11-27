"""Match the synthetic grayscale range to reference XYZ-IBD crop statistics."""
import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from .render_dataset import SCENE_SPLITS, encode

PROFILE = "xyzibd-gear-gray-v1"


def atomic_bytes(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(data)
    temp.replace(path)


def decode(path):
    pixels = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if pixels is None:
        raise ValueError(f"Cannot decode {path}")
    return pixels


def finish(root, annotation, seed):
    row = json.loads(annotation.read_text(encoding="utf-8"))
    image_path = root / row["image"]
    staged = image_path.with_suffix(".tone")
    if row.get("photometric_profile") == PROFILE:
        staged.unlink(missing_ok=True)
        return
    if not staged.is_file():
        rng = np.random.default_rng(np.random.SeedSequence([seed, row["scene_id"], 73815]))
        gain, offset = rng.uniform(.87, .93), rng.uniform(-31., -23.)
        lut = np.clip(gain * np.arange(256) + offset, 0, 255).astype(np.uint8)
        corrected = cv2.LUT(decode(image_path), lut)
        ok, pixels = cv2.imencode(".jpg", corrected, [cv2.IMWRITE_JPEG_QUALITY, 96])
        if not ok:
            raise ValueError(f"Cannot encode {image_path}")
        atomic_bytes(staged, pixels.tobytes())
    corrected = decode(staged)
    for obj in row["objects"]:
        left, top, width, height = obj["crop_xywh"]
        roi = corrected[top:top + height, left:left + width]
        encode(root / obj["crop_image"], roi, 96)
    atomic_bytes(image_path, staged.read_bytes())
    row["photometric_profile"] = PROFILE
    atomic_bytes(annotation, json.dumps(row, separators=(",", ":")).encode("utf-8"))
    staged.unlink()


def apply_profile(root, workers):
    settings = json.loads((root / "generation.json").read_text(encoding="utf-8"))
    _ = (root / "summary.json").stat()
    paths = [path for split in SCENE_SPLITS for path in sorted((root / "annotations" / split).glob("*.json"))]
    if len(paths) != settings["scenes"]:
        raise ValueError("Complete scene generation before toning the images")
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, _ in enumerate(pool.map(lambda path: finish(root, path, settings["seed"]), paths), 1):
            if i % 300 == 0 or i == len(paths):
                print(f"Tone matched {i}/{len(paths)} scenes", flush=True)
    profile = dict(id=PROFILE, gain=[.87, .93], gray_offset=[-31., -23.], seed=73815,
                   reference="XYZ-IBD object 000002, validation scene 000010, views 0–4")
    atomic_bytes(root / "appearance.json", json.dumps(profile, indent=2, ensure_ascii=False).encode("utf-8"))
