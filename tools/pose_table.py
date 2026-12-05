"""Build the dissertation comparison table from a compare_pose paired_errors.csv."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


def summary(path: Path):
    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    levels = sorted({int(r["visibility_level"]) for r in rows}, reverse=True)
    out = {}
    for level in levels + ["all"]:
        subset = [r for r in rows if level == "all" or int(r["visibility_level"]) == level]
        ours = [r for r in subset if r["ours_deg"] not in ("", "None")]
        mega = [r for r in subset if r["megapose_deg"] not in ("", "None")]
        common = [r for r in subset if r["ours_deg"] not in ("", "None")
                  and r["megapose_deg"] not in ("", "None")]
        entry = {
            "frames": len(subset),
            "ours_issued": len(ours),
            "mega_issued": len(mega),
            "common": len(common),
            "ours_med": (float(np.median([float(r["ours_deg"]) for r in common])),
                         float(np.median([float(r["ours_mm"]) for r in common]))) if common else None,
            "mega_med": (float(np.median([float(r["megapose_deg"]) for r in common])),
                         float(np.median([float(r["megapose_mm"]) for r in common]))) if common else None,
            "ours_all_med": (float(np.median([float(r["ours_deg"]) for r in ours])),
                             float(np.median([float(r["ours_mm"]) for r in ours]))) if ours else None,
            "mega_all_med": (float(np.median([float(r["megapose_deg"]) for r in mega])),
                             float(np.median([float(r["megapose_mm"]) for r in mega]))) if mega else None,
        }
        out[level] = entry
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    table = summary(args.csv)
    print("| Видимость | Кадров | Наших поз | Поз MegaPose | Общих | Наши, общие (град / мм) | "
          "MegaPose, общие (град / мм) | Наши, все (град / мм) | MegaPose, все (град / мм) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for level, e in table.items():
        label = f"{level} %" if level != "all" else "все"
        ours = f"{e['ours_med'][0]:.2f} / {e['ours_med'][1]:.2f}" if e["ours_med"] else "—"
        mega = f"{e['mega_med'][0]:.2f} / {e['mega_med'][1]:.2f}" if e["mega_med"] else "—"
        ours_all = f"{e['ours_all_med'][0]:.2f} / {e['ours_all_med'][1]:.2f}" if e["ours_all_med"] else "—"
        mega_all = f"{e['mega_all_med'][0]:.2f} / {e['mega_all_med'][1]:.2f}" if e["mega_all_med"] else "—"
        print(f"| {label} | {e['frames']} | {e['ours_issued']} | {e['mega_issued']} | {e['common']} | "
              f"{ours} | {mega} | {ours_all} | {mega_all} |")


if __name__ == "__main__":
    main()
