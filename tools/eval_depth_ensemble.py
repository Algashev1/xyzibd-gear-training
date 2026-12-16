"""Evaluate an ensemble of depth-v4 checkpoints (mean of predicted Z) on a split."""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import torch


def load_module(path):
    spec = importlib.util.spec_from_file_location("depth_v4", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", type=Path, nargs="+", required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--code", type=Path, default=Path("downloads/xyzibd-gear-depth-v4__train_depth_v4.py"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--batch", type=int, default=128)
    a = ap.parse_args()
    mod = load_module(a.code.resolve())
    rows = mod.read_rows(a.data / "depth" / f"{a.split}.csv", {"det", "jit"}, False)
    dataset = mod.Crops(a.data, a.split, rows, "fixed", 224, False)
    loader = torch.utils.data.DataLoader(dataset, a.batch, num_workers=0)
    predictions = []
    for weight in a.weights:
        ck = torch.load(weight.resolve(strict=True), map_location="cpu", weights_only=False)
        net = mod.Net(False, 7).to("cuda")
        net.load_state_dict(ck["model"])
        net.eval()
        preds = []
        with torch.no_grad():
            for x, f, _ in loader:
                preds.append(net(x.to("cuda"), f.to("cuda")).float().cpu())
        predictions.append(torch.cat(preds).numpy())
        single = mod.depth_from(predictions[-1], rows, "fixed")
        truth = np.array([float(r["tz"]) for r in rows])
        err = np.abs(single - truth)
        print(weight.name, "median", round(float(np.median(err)), 3), "p90", round(float(np.percentile(err, 90)), 3))
    mean = np.mean(predictions, axis=0)
    z = mod.depth_from(mean, rows, "fixed")
    truth = np.array([float(r["tz"]) for r in rows])
    err = z - truth
    print("ENSEMBLE median", round(float(np.median(np.abs(err))), 3), "p90", round(float(np.percentile(np.abs(err), 90)), 3),
          "within5", round(float((np.abs(err) < 5).mean()), 4), "within10", round(float((np.abs(err) < 10).mean()), 4),
          "bias", round(float(np.median(err)), 3))


if __name__ == "__main__":
    main()
