"""Evaluate a depth v4 checkpoint (box or fixed mode) on the test/val split of a depth dataset."""
import argparse
import importlib.util
import json
from pathlib import Path

import torch


def load_module(path):
    spec = importlib.util.spec_from_file_location("depth_v4", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--code", type=Path, default=Path("downloads/xyzibd-gear-depth-v4__train_depth_v4.py"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", default="depth")
    a = ap.parse_args()
    mod = load_module(a.code.resolve())
    ck = torch.load(a.weights.resolve(strict=True), map_location="cpu", weights_only=False)
    mode, size, nfeat = ck.get("mode", "fixed"), ck.get("size", 224), ck.get("nfeat", 7)
    rows = mod.read_rows(a.data / "depth" / f"{a.split}.csv", {"det", "jit"}, False)
    dataset = mod.Crops(a.data, a.split, rows, mode, size, False)
    loader = torch.utils.data.DataLoader(dataset, a.batch, num_workers=0)
    net = mod.Net(False, nfeat).to("cuda")
    net.load_state_dict(ck["model"])
    metrics = mod.evaluate(net, loader, rows, mode, "cuda")
    result = dict(weights=str(a.weights), data=str(a.data), split=a.split, mode=mode, size=size,
                  windows=len(rows), metrics=metrics)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"{a.name}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()
