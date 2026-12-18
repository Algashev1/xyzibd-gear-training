"""Direct 5-DoF pose regressor for the bushing (obj_000017) from its crops.

Predicts the part axis, the flange-centre image point and the flange-centre depth; the model origin
translation follows from t = C - 22.35 * n. Yaw is unobservable for this rotationally symmetric part.
Trained on the existing KP5 bushing crops with ground-truth poses from depth/<split>.csv.
"""
import argparse
import csv
import math
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import models

ROOT = Path(__file__).resolve().parents[1]
FLANGE_Z = 22.35


def letterbox(img, size):
    h, w = img.shape
    k = size / max(h, w)
    small = cv2.resize(img, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA)
    out = np.full((size, size), 114, np.uint8)
    y, x = (size - small.shape[0]) // 2, (size - small.shape[1]) // 2
    out[y:y + small.shape[0], x:x + small.shape[1]] = small
    return out


class CropPose(Dataset):
    def __init__(self, crops, split, limit=None, size=224):
        self.root = Path(crops) / "obj_000017"
        with open(self.root / "depth" / f"{split}.csv", encoding="ascii") as f:
            rows = list(csv.DictReader(f))
        self.rows = []
        for row in rows:
            if limit and len(self.rows) >= limit:
                break
            rec = {k: (row[k] if k == "name" else float(row[k])) for k in row}
            if not (self.root / "images" / split / f"{rec['name']}.jpg").is_file():
                continue
            self.rows.append(rec)
        self.split = split
        self.size = size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = cv2.imdecode(np.fromfile(str(self.root / "images" / self.split / f"{r['name']}.jpg"),
                                       dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        crop = letterbox(img, self.size)
        image = torch.from_numpy(crop).float().div(255).sub(.45).div(.25)
        image = image[None].repeat(3, 1, 1)
        K = np.array([[r["fx"], 0, r["cx"]], [0, r["fy"], r["cy"]], [0, 0, 1]], float)
        R = np.array([[r[f"r{rr}{cc}"] for cc in range(3)] for rr in range(3)], float)
        t = np.array([r["tx"], r["ty"], r["tz"]], float)
        n = R[:, 2]
        C = t + FLANGE_Z * n
        uv = K @ C
        uv = uv[:2] / uv[2]
        uv_crop = (uv - [r["crop_x"], r["crop_y"]]) / [r["crop_w"], r["crop_h"]]
        feat = np.array([
            (r["crop_x"] + r["crop_w"] / 2 - r["cx"]) / r["fx"],
            (r["crop_y"] + r["crop_h"] / 2 - r["cy"]) / r["fy"],
            r["crop_w"] / r["fx"], r["crop_h"] / r["fy"],
            (r["box_x"] + r["box_w"] / 2 - r["crop_x"]) / r["crop_w"] - .5,
            (r["box_y"] + r["box_h"] / 2 - r["crop_y"]) / r["crop_h"] - .5,
            r["box_w"] / r["crop_w"], r["box_h"] / r["crop_h"],
        ], np.float32)
        geom = np.array([r["fx"], r["fy"], r["cx"], r["cy"],
                         r["crop_x"], r["crop_y"], r["crop_w"], r["crop_h"]], np.float32)
        return (image, torch.from_numpy(feat), torch.from_numpy(n.astype(np.float32)),
                torch.from_numpy(uv_crop.astype(np.float32)), torch.tensor(C[2], dtype=torch.float32),
                torch.from_numpy(geom), torch.from_numpy(t.astype(np.float32)))


class PoseNet(nn.Module):
    def __init__(self, nfeat=8, pretrained=True):
        super().__init__()
        try:
            backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        except Exception:
            backbone = models.resnet18(weights=None)
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.mlp = nn.Sequential(nn.Linear(512 + nfeat, 256), nn.ReLU(),
                                 nn.Linear(256, 128), nn.ReLU())
        self.axis = nn.Linear(128, 3)
        self.uv = nn.Linear(128, 2)
        self.z = nn.Linear(128, 1)
        nn.init.constant_(self.uv.bias, 0.5)
        nn.init.constant_(self.z.bias, 0.7)

    def forward(self, x, f):
        h = self.mlp(torch.cat([self.backbone(x), f], 1))
        n = F.normalize(self.axis(h), dim=1)
        return n, self.uv(h), self.z(h).squeeze(1) * 1000.0


def criterion(n_pred, uv_pred, z_pred, n_gt, uv_gt, z_gt, geom, t_gt):
    cos = (n_pred * n_gt).sum(1).clamp(-1 + 1e-6, 1 - 1e-6)
    angle = torch.rad2deg(torch.acos(cos))
    fx, fy, cx, cy, cx0, cy0, cw, ch = geom.unbind(1)
    u = cx0 + uv_pred[:, 0] * cw
    v = cy0 + uv_pred[:, 1] * ch
    Cx = (u - cx) / fx * z_pred
    Cy = (v - cy) / fy * z_pred
    t = torch.stack([Cx, Cy, z_pred], 1) - FLANGE_Z * n_pred
    trans = (t - t_gt).norm(dim=1)
    l_rot = F.smooth_l1_loss(angle / 5.0, torch.zeros_like(angle), beta=0.2)
    l_trans = F.smooth_l1_loss(trans / 5.0, torch.zeros_like(trans), beta=0.2)
    return l_rot + l_trans, angle.detach(), trans.detach()


def evaluate(model, loader, device):
    model.eval()
    angles, trans, losses = [], [], []
    with torch.inference_mode():
        for image, feat, n_gt, uv_gt, z_gt, geom, t_gt in loader:
            image, feat = image.to(device), feat.to(device)
            n_gt, uv_gt, z_gt, geom, t_gt = (x.to(device) for x in (n_gt, uv_gt, z_gt, geom, t_gt))
            n, uv, z = model(image, feat)
            loss, a, t = criterion(n, uv, z, n_gt, uv_gt, z_gt, geom, t_gt)
            angles.append(a.cpu())
            trans.append(t.cpu())
            losses.append(loss.item())
    angle = torch.cat(angles).numpy()
    trans = torch.cat(trans).numpy()
    precise = int(np.sum((angle < 5) & (trans < 5)))
    return (float(np.median(angle)), float(np.median(trans)), precise, len(angle),
            float(np.mean(losses)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", type=Path, default=ROOT / "work/crops/kp5_v5")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--limit-train", type=int)
    ap.add_argument("--limit-val", type=int, default=20000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=20261218)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    if a.device == "cpu" or not torch.cuda.is_available():
        device = torch.device("cpu")
    elif a.device.startswith("cuda"):
        device = torch.device(a.device)
    else:
        device = torch.device(f"cuda:{a.device}")
    train_ds = CropPose(a.crops, "train", a.limit_train, a.imgsz)
    val_ds = CropPose(a.crops, "val", a.limit_val, a.imgsz)
    train_loader = DataLoader(train_ds, batch_size=a.batch, shuffle=True, num_workers=a.workers,
                              pin_memory=device.type == "cuda", drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=a.batch, shuffle=False, num_workers=a.workers,
                            pin_memory=device.type == "cuda")
    model = PoseNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    a.out.mkdir(parents=True, exist_ok=True)
    best = None
    for epoch in range(a.epochs):
        model.train()
        total = 0.0
        for image, feat, n_gt, uv_gt, z_gt, geom, t_gt in train_loader:
            image, feat = image.to(device), feat.to(device)
            n_gt, uv_gt, z_gt, geom, t_gt = (x.to(device) for x in (n_gt, uv_gt, z_gt, geom, t_gt))
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                n, uv, z = model(image, feat)
                loss, _, _ = criterion(n, uv, z, n_gt, uv_gt, z_gt, geom, t_gt)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item()
        sched.step()
        med_a, med_t, precise, nval, val_loss = evaluate(model, val_loader, device)
        print(f"epoch {epoch + 1}/{a.epochs} train {total / max(len(train_loader), 1):.3f} "
              f"val_loss {val_loss:.3f} rot {med_a:.2f} trans {med_t:.2f} precise {precise}/{nval}",
              flush=True)
        score = (precise, -val_loss)
        if best is None or score > best:
            best = score
            torch.save({"model": model.state_dict(), "epoch": epoch + 1, "precise": precise,
                        "n": nval, "rot": med_a, "trans": med_t, "imgsz": a.imgsz,
                        "nfeat": 8}, a.out / "best.pt")
    print("best score", best)


if __name__ == "__main__":
    main()
