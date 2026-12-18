"""Bushing 5-DoF pose regressor on fixed 320-px windows (same windows as the box-depth dataset)."""
import argparse
import csv
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from train_pose_regressor import FLANGE_Z, PoseNet, criterion, evaluate

ROOT = Path(__file__).resolve().parents[1]
WIN = 320


class WindowPose(Dataset):
    def __init__(self, root, split, limit=None, size=224):
        self.root = Path(root)
        with open(self.root / "depth" / f"{split}.csv", encoding="ascii") as f:
            rows = list(csv.DictReader(f))
        self.rows = []
        for row in rows:
            if limit and len(self.rows) >= limit:
                break
            rec = {k: (row[k] if k in ("name", "source", "split", "variant") else float(row[k])) for k in row}
            if (self.root / "images" / split / f"{rec['name']}.jpg").is_file():
                self.rows.append(rec)
        self.split = split
        self.size = size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = cv2.imdecode(np.fromfile(str(self.root / "images" / self.split / f"{r['name']}.jpg"),
                                       dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)
        image = torch.from_numpy(img).float().div(255).sub(.45).div(.25)[None].repeat(3, 1, 1)
        K = np.array([[r["fx"], 0, r["cx"]], [0, r["fy"], r["cy"]], [0, 0, 1]], float)
        R = np.array([[r[f"r{rr}{cc}"] for cc in range(3)] for rr in range(3)], float)
        t = np.array([r["tx"], r["ty"], r["tz"]], float)
        n = R[:, 2]
        C = t + FLANGE_Z * n
        uv = K @ C
        uv = uv[:2] / uv[2]
        uv_win = (uv - [r["win_x"], r["win_y"]]) / WIN
        feat = np.array([
            (r["win_x"] + WIN / 2 - r["cx"]) / r["fx"],
            (r["win_y"] + WIN / 2 - r["cy"]) / r["fy"],
            WIN / r["fx"], WIN / r["fy"],
            (r["box_x"] + r["box_w"] / 2 - r["win_x"]) / WIN - .5,
            (r["box_y"] + r["box_h"] / 2 - r["win_y"]) / WIN - .5,
            r["box_w"] / WIN, r["box_h"] / WIN,
        ], np.float32)
        geom = np.array([r["fx"], r["fy"], r["cx"], r["cy"], r["win_x"], r["win_y"], WIN, WIN], np.float32)
        return (image, torch.from_numpy(feat), torch.from_numpy(n.astype(np.float32)),
                torch.from_numpy(uv_win.astype(np.float32)), torch.tensor(C[2], dtype=torch.float32),
                torch.from_numpy(geom), torch.from_numpy(t.astype(np.float32)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "work/depth/parts/obj_000017")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--limit-train", type=int)
    ap.add_argument("--limit-val", type=int, default=20000)
    ap.add_argument("--device", default="0")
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
    train_ds = WindowPose(a.data, "train", a.limit_train, a.imgsz)
    val_ds = WindowPose(a.data, "val", a.limit_val, a.imgsz)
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
                        "n": nval, "rot": med_a, "trans": med_t, "imgsz": a.imgsz, "window": True,
                        "nfeat": 8}, a.out / "best.pt")
    print("best score", best)


if __name__ == "__main__":
    main()
