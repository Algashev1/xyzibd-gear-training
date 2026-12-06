"""Train and evaluate a direct 3D-box regressor (centre + orientation) on synthetic crops."""
import argparse
import json
import math
import random
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[1]
DATA_ZIP = ROOT / "pose-pilot-src" / "xyzibd-gear-dataset-v1.zip"
LABEL = "obj_000002"
DIAMETER = 74.0627


def rot6d(r):
    return np.array(r)[:, :2].reshape(-1).astype(np.float32)


def rot_from_6d(v):
    a = v[:3]
    b = v[3:]
    a = a / (np.linalg.norm(a) + 1e-9)
    b = b - a * np.dot(a, b)
    b = b / (np.linalg.norm(b) + 1e-9)
    c = np.cross(a, b)
    return np.stack([a, b, c], axis=1)


def tz_prior(k, bbox):
    bw, bh = bbox[2] - bbox[0], bbox[3] - bbox[1]
    fmean = 0.5 * (k[0, 0] + k[1, 1])
    return fmean * DIAMETER / max(1.0, float(max(bw, bh)))


def orthonormalize_torch(v):
    a = v[:, :3]
    b = v[:, 3:]
    a = a / (a.norm(dim=1, keepdim=True) + 1e-9)
    b = b - (a * b).sum(dim=1, keepdim=True) * a
    b = b / (b.norm(dim=1, keepdim=True) + 1e-9)
    c = torch.cross(a, b, dim=1)
    return torch.stack([a, b, c], dim=2)


class CropDataset(Dataset):
    def __init__(self, samples, size=224, training=True):
        self.samples = samples
        self.size = size
        self.training = training
        self.normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image, bbox, t_mm, r, k = self.samples[index]
        h, w = image.shape[:2]
        x1, y1, x2, y2 = bbox
        bw, bh = x2 - x1, y2 - y1
        x1 = int(max(0, x1 - 0.1 * bw)); y1 = int(max(0, y1 - 0.1 * bh))
        x2 = int(min(w, x2 + 0.1 * bw)); y2 = int(min(h, y2 + 0.1 * bh))
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            crop = image
            x1 = y1 = 0
        crop = cv2.resize(crop, (self.size, self.size))
        fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
        u = fx * t_mm[0] / t_mm[2] + cx
        v = fy * t_mm[1] / t_mm[2] + cy
        cw, ch = max(1, x2 - x1), max(1, y2 - y1)
        un = (u - x1) / cw
        vn = (v - y1) / ch
        tensor = torch.from_numpy(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255.0
        tensor = self.normalize(tensor)
        fmean = 0.5 * (fx + fy)
        tz0 = fmean * DIAMETER / max(1.0, float(max(bw, bh)))
        target = torch.tensor([math.log(t_mm[2] / tz0), un, vn], dtype=torch.float32)
        return tensor, target, torch.tensor(np.asarray(r, dtype=np.float32))


class BoxNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, 9)

    def forward(self, x):
        return self.backbone(x)


def load_samples(min_count, seed=3):
    rng = random.Random(seed)
    samples = []
    with zipfile.ZipFile(DATA_ZIP) as zf:
        names = sorted(n for n in zf.namelist() if n.startswith("gear/annotations/train/") and n.endswith(".json"))
        rng.shuffle(names)
        for name in names:
            if len(samples) >= min_count:
                break
            ann = json.loads(zf.read(name))
            image = cv2.imdecode(np.frombuffer(zf.read("gear/" + ann["image"]), np.uint8), cv2.IMREAD_COLOR)
            k = np.array(ann["K"], dtype=np.float32)
            for obj in ann["objects"]:
                if obj["visible_fraction"] < 0.3:
                    continue
                x, y, w, h = obj["bbox_xywh"]
                samples.append((image, (x, y, x + w, y + h), np.array(obj["t_mm"], np.float32),
                                np.array(obj["R"], np.float32), k))
                if len(samples) >= min_count:
                    break
    return samples


def train(args):
    samples = load_samples(args.samples)
    split = int(len(samples) * 0.9)
    train_ds = CropDataset(samples[:split], args.size, True)
    val_ds = CropDataset(samples[split:], args.size, False)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = BoxNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.SmoothL1Loss(beta=0.1)
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for images, targets, rots in train_loader:
            images, targets, rots = images.to(device), targets.to(device), rots.to(device)
            pred = model(images)
            rot_pred = orthonormalize_torch(pred[:, 3:])
            loss = loss_fn(pred[:, :3], targets[:, :3]) + 2.0 * loss_fn(rot_pred, rots)
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(images)
        scheduler.step()
        model.eval()
        errors = []
        with torch.no_grad():
            for images, targets, rots in val_loader:
                pred = model(images.to(device)).cpu().numpy()
                gt = targets.numpy()
                tz = np.exp(gt[:, 0]); tz_p = np.exp(pred[:, 0])
                errors.append(np.abs(tz - tz_p) / tz)
        mape = float(np.mean(np.concatenate(errors)))
        print(f"epoch {epoch + 1}/{args.epochs} loss {total / len(train_ds):.4f} val tz rel err {mape:.3f}", flush=True)
    torch.save({"model": model.state_dict(), "size": args.size}, ROOT / "models" / "bbox3d_resnet18_baseline.pt")
    print("saved", ROOT / "models" / "bbox3d_resnet18_baseline.pt")


def evaluate(args):
    ckpt = torch.load(ROOT / "models" / "bbox3d_resnet18_baseline.pt", map_location="cpu", weights_only=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = BoxNet().to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    manifest = json.loads((ROOT / "pose-test-200" / "manifest.json").read_text(encoding="utf-8"))
    predictions = {}
    for frame in manifest["frames"]:
        fid = frame["frame_id"]
        example = ROOT / "pose-test-200" / "examples" / fid
        image = cv2.imread(str(example / "image_rgb.png"))
        if image is None:
            continue
        camera = json.loads((example / "camera_data.json").read_text(encoding="utf-8"))
        k = np.array(camera["K"], dtype=np.float64).reshape(3, 3)
        x1, y1, x2, y2 = frame["bbox_xyxy"]
        bw, bh = x2 - x1, y2 - y1
        cx1 = int(max(0, x1 - 0.1 * bw)); cy1 = int(max(0, y1 - 0.1 * bh))
        cx2 = int(min(image.shape[1], x2 + 0.1 * bw)); cy2 = int(min(image.shape[0], y2 + 0.1 * bh))
        crop = image[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            continue
        crop = cv2.resize(crop, (ckpt["size"], ckpt["size"]))
        tensor = torch.from_numpy(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255.0
        tensor = normalize(tensor).unsqueeze(0).to(device)
        with torch.no_grad():
            pred = model(tensor).cpu().numpy()[0]
        tz = float(tz_prior(k, (x1, y1, x2, y2)) * np.exp(pred[0]))
        cw, ch = max(1, cx2 - cx1), max(1, cy2 - cy1)
        u = cx1 + pred[1] * cw
        v = cy1 + pred[2] * ch
        fx, fy, ccx, ccy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
        tx = (u - ccx) * tz / fx
        ty = (v - ccy) * tz / fy
        r = rot_from_6d(pred[3:])
        predictions[fid] = {"R": r.tolist(), "t_mm": [tx, ty, tz]}
    out = ROOT / "ours_bbox3d_baseline.json"
    out.write_text(json.dumps(predictions, indent=1), encoding="utf-8")
    print("frames", len(predictions), "written", out)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p_train = sub.add_parser("train")
    p_train.add_argument("--samples", type=int, default=16000)
    p_train.add_argument("--epochs", type=int, default=25)
    p_train.add_argument("--batch", type=int, default=96)
    p_train.add_argument("--size", type=int, default=224)
    p_eval = sub.add_parser("eval")
    args = parser.parse_args()
    if args.command == "train":
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
