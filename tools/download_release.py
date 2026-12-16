"""Download all chunk assets of a GitHub release into downloads/<tag>/chunks."""
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

TAG = sys.argv[1]
REPO = "Algashev1/xyzibd-gear-training"
ROOT = Path(__file__).resolve().parents[1]
CHUNKS = ROOT / "downloads" / TAG / "chunks"
CHUNKS.mkdir(parents=True, exist_ok=True)


def api(url):
    req = urllib.request.Request(url, headers={"User-Agent": "dsh"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


assets = api(f"https://api.github.com/repos/{REPO}/releases/tags/{TAG}")["assets"]
assets = [a for a in assets if a["name"].endswith(tuple(f".{i:03d}" for i in range(1000)))]
print(f"{TAG}: {len(assets)} chunk assets", flush=True)


def fetch(a):
    dest = CHUNKS / a["name"]
    if dest.is_file() and dest.stat().st_size == a["size"]:
        return 0
    for attempt in range(1, 6):
        try:
            tmp = dest.with_suffix(dest.suffix + ".part")
            with urllib.request.urlopen(a["browser_download_url"], timeout=300) as r, tmp.open("wb") as f:
                while True:
                    block = r.read(1 << 20)
                    if not block:
                        break
                    f.write(block)
            if tmp.stat().st_size != a["size"]:
                raise ValueError(f"size {tmp.stat().st_size} != {a['size']}")
            os.replace(tmp, dest)
            return a["size"]
        except Exception as exc:  # noqa: BLE001
            print(f"retry {a['name']} ({attempt}): {exc}", flush=True)
            time.sleep(2 * attempt)
    raise RuntimeError(f"failed {a['name']}")


done = 0
start = time.time()
with ThreadPoolExecutor(max_workers=8) as pool:
    future = {pool.submit(fetch, a): a for a in assets}
    for i, f in enumerate(as_completed(future), 1):
        done += f.result()
        if i % 25 == 0 or i == len(assets):
            rate = done / max(time.time() - start, 1) / 1e6
            print(f"{i}/{len(assets)}  {done/1e9:.2f} GB  {rate:.1f} MB/s", flush=True)
print("done", flush=True)
