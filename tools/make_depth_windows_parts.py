"""Fixed-scale depth windows (320 px) for KP5 parts 4/8/16/17 from the KP5 scene annotations.

Output layout matches xyzibd-gear-depth-v4 so train_depth_v4.py can train it directly:
  <out>/obj_XXXXXX/images/<split>/<name>.jpg
  <out>/obj_XXXXXX/depth/<split>.csv
Two variants per instance: 'gt' (exact visible box) and 'jit' (box perturbed by real detector errors).
At inference the detector box is used, so 'jit' covers the realistic case.
"""
import argparse
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WIN = 320
PARTS = (4, 8, 16, 17)


def window(img, cx, cy):
    h, w = img.shape
    x0, y0 = int(round(cx - WIN / 2)), int(round(cy - WIN / 2))
    out = np.full((WIN, WIN), 114, np.uint8)
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(w, x0 + WIN), min(h, y0 + WIN)
    if xb > xa and yb > ya:
        out[ya - y0:yb - y0, xa - x0:xb - x0] = img[ya:yb, xa:xb]
    return out, x0, y0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=Path, default=ROOT / "work/datasets/xyzibd_kp5")
    ap.add_argument("--out", type=Path, default=ROOT / "work/depth/parts")
    ap.add_argument("--errors", type=Path, default=ROOT / "downloads/box_errors_real.json")
    ap.add_argument("--parts", type=int, nargs="*", default=list(PARTS))
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--quality", type=int, default=90)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    errors = np.asarray(json.loads(a.errors.read_text())["rows"], float)
    head = ("name,source,split,variant,fx,fy,cx,cy,win_x,win_y,box_x,box_y,box_w,box_h,"
            "gt_x,gt_y,gt_w,gt_h,visible_fraction,fits,tx,ty,tz," + ",".join(f"r{i}{j}" for i in range(3) for j in range(3)))
    for part in a.parts:
        for split in ("train", "val", "test"):
            (a.out / f"obj_{part:06d}" / "images" / split).mkdir(parents=True, exist_ok=True)
        (a.out / f"obj_{part:06d}" / "depth").mkdir(parents=True, exist_ok=True)

    def build(ann):
        rec = json.loads(ann.read_text(encoding="utf-8"))
        split = ann.parent.name
        objs = [o for o in rec["objects"] if o.get("obj_id") in a.parts and o.get("visible_fraction", 0) >= .1]
        if not objs:
            return []
        img = cv2.imdecode(np.fromfile(str(a.scenes / rec["image"]), np.uint8), cv2.IMREAD_GRAYSCALE)
        h, w = img.shape
        K = np.asarray(rec["K"], float)
        rng = np.random.default_rng(np.random.SeedSequence([a.seed, rec["scene_id"]]))
        rows = {p: [] for p in a.parts}
        for o in objs:
            part = o["obj_id"]
            x, y, bw, bh = o["bbox_xywh"]
            samples = [("gt", (x, y, bw, bh))]
            dx, dy, sw, sh = errors[rng.integers(len(errors))] * rng.uniform(.8, 1.6)
            cx, cy = x + bw / 2 + dx * bw, y + bh / 2 + dy * bh
            jw, jh = bw * np.exp(sw), bh * np.exp(sh)
            jx, jy = max(0., cx - jw / 2), max(0., cy - jh / 2)
            samples.append(("jit", (jx, jy, min(w, cx + jw / 2) - jx, min(h, cy + jh / 2) - jy)))
            for variant, (bx, by, bwd, bhd) in samples:
                if bwd < 10 or bhd < 10:
                    continue
                win, x0, y0 = window(img, bx + bwd / 2, by + bhd / 2)
                px, py = .08 * bwd, .08 * bhd
                fits = int(bx - px >= x0 and by - py >= y0 and bx + bwd + px <= x0 + WIN and by + bhd + py <= y0 + WIN)
                name = f"kp5_{rec['scene_id']:06d}_{o['instance']:03d}_{variant}"
                ok, buf = cv2.imencode(".jpg", win, [cv2.IMWRITE_JPEG_QUALITY, a.quality])
                buf.tofile(str(a.out / f"obj_{part:06d}" / "images" / split / f"{name}.jpg"))
                R = np.asarray(o["R"], float).ravel()
                t = o["t_mm"]
                vals = [K[0, 0], K[1, 1], K[0, 2], K[1, 2], x0, y0, bx, by, bwd, bhd,
                        x, y, bw, bh, o["visible_fraction"], fits, *t, *R]
                rows[part].append(",".join([name, "kp5", split, variant] + [f"{v:.6g}" for v in vals]))
        return [(p, split, rows[p]) for p in a.parts if rows[p]]

    for split in ("train", "val", "test"):
        anns = sorted((a.scenes / "annotations" / split).glob("*.json"))
        collected = {p: [head] for p in a.parts}
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            for index, chunks in enumerate(pool.map(build, anns), 1):
                for part, chunk_split, rows in chunks:
                    collected[part].extend(rows)
                if index % 200 == 0 or index == len(anns):
                    print(split, index, "/", len(anns), flush=True)
        for part in a.parts:
            (a.out / f"obj_{part:06d}" / "depth" / f"{split}.csv").write_text(
                "\n".join(collected[part]) + "\n", encoding="ascii")
            print(f"obj_{part:06d}", split, len(collected[part]) - 1, flush=True)


if __name__ == "__main__":
    main()
