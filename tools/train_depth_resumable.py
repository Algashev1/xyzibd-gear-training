"""Resumable wrapper around the release depth trainer (per-epoch last.pt + --resume)."""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

RELEASE = Path(r"C:\Users\Algashev\Documents\GitHub\xyzibd-gear-training\.tmp\gear_v3_code\tools")
sys.path.insert(0, str(RELEASE))
import train_depth_refiner as release  # noqa: E402


def load_release():
    return release

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("runs/depth"))
    parser.add_argument("--size", type=int, default=160)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", type=Path, help="continue from last.pt")
    args = parser.parse_args()

    release = load_release()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    train = release.Crops(args.data, "train", args.size, args.limit)
    val = release.Crops(args.data, "val", args.size, args.limit and args.limit // 5)
    loader = torch.utils.data.DataLoader(train, args.batch, shuffle=True, num_workers=args.workers, drop_last=True)
    val_loader = torch.utils.data.DataLoader(val, args.batch, num_workers=args.workers)

    net = release.Net(not args.no_pretrained).to(args.device)
    optimizer = torch.optim.AdamW(net.parameters(), args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr, total_steps=args.epochs * len(loader))

    start_epoch, best, log = 0, 1e9, []
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=args.device, weights_only=False)
        net.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = checkpoint["epoch"]
        best = checkpoint.get("best", best)
        log = checkpoint.get("log", [])
        print(f"resumed from epoch {start_epoch}, best median {best:.2f} mm", flush=True)

    for epoch in range(start_epoch, args.epochs):
        net.train()
        start = time.time()
        total = 0.0
        for images, features, target in loader:
            images, features, target = images.to(args.device), features.to(args.device), target.to(args.device)
            loss = nn.functional.smooth_l1_loss(net(images, features), target, beta=.02)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item()
        metrics, _ = release.evaluate(net, val_loader, val.rows, args.device)
        metrics.update(epoch=epoch + 1, train_loss=total / len(loader), seconds=round(time.time() - start, 1))
        log.append(metrics)
        print(metrics, flush=True)
        improved = metrics["median_mm"] < best
        if improved:
            best = metrics["median_mm"]
            torch.save(dict(model=net.state_dict(), size=args.size), args.out / "best.pt")
        torch.save(dict(model=net.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                        epoch=epoch + 1, best=best, log=log, size=args.size), args.out / "last.pt")
        (args.out / "log.json").write_text(json.dumps(log, indent=1))
    print(f"done: best median {best:.2f} mm", flush=True)


if __name__ == "__main__":
    main()

