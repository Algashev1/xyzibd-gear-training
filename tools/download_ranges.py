"""Parallel HTTP range downloader (resumable) for large files such as the XYZ-IBD val archive."""
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

URL = sys.argv[1]
OUT = Path(sys.argv[2])
PARTS = Path(str(OUT) + ".parts")
CHUNK = int(sys.argv[3]) if len(sys.argv) > 3 else 32 << 20
THREADS = int(sys.argv[4]) if len(sys.argv) > 4 else 16

PARTS.mkdir(parents=True, exist_ok=True)


def head(url):
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "dsh"})
    with urllib.request.urlopen(req, timeout=120) as r:
        size = int(r.headers["Content-Length"])
        return size, r.geturl()


size, final_url = head(URL)
print(f"size {size/1e9:.2f} GB, url {final_url}", flush=True)
starts = list(range(0, size, CHUNK))
meta = PARTS / "meta.json"
if meta.exists():
    old = json.loads(meta.read_text())
    if old.get("size") != size or old.get("url") != final_url:
        raise SystemExit("existing partial download has different source; remove .parts")
meta.write_text(json.dumps(dict(size=size, url=final_url, chunk=CHUNK)))


def fetch(i):
    start = starts[i]
    end = min(size, start + CHUNK) - 1
    dest = PARTS / f"{i:05d}"
    if dest.is_file() and dest.stat().st_size == end - start + 1:
        return 0
    for attempt in range(1, 8):
        try:
            req = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end}", "User-Agent": "dsh"})
            with urllib.request.urlopen(req, timeout=300) as r, dest.open("wb") as f:
                while True:
                    block = r.read(1 << 20)
                    if not block:
                        break
                    f.write(block)
            if dest.stat().st_size != end - start + 1:
                raise ValueError(f"short read {dest.stat().st_size}/{end - start + 1}")
            return dest.stat().st_size
        except Exception as exc:  # noqa: BLE001
            print(f"retry part {i} ({attempt}): {exc}", flush=True)
            time.sleep(2 * attempt)
    raise RuntimeError(f"failed part {i}")


done = 0
start_t = time.time()
with ThreadPoolExecutor(max_workers=THREADS) as pool:
    futures = {pool.submit(fetch, i): i for i in range(len(starts))}
    for n, f in enumerate(as_completed(futures), 1):
        done += f.result()
        if n % 10 == 0 or n == len(starts):
            print(f"{n}/{len(starts)} parts, {done/1e9:.2f} GB, {done/max(time.time()-start_t,1)/1e6:.1f} MB/s", flush=True)

print("concatenating", flush=True)
with OUT.open("wb") as out:
    for i in range(len(starts)):
        with (PARTS / f"{i:05d}").open("rb") as f:
            while True:
                block = f.read(1 << 22)
                if not block:
                    break
                out.write(block)
print(f"done {OUT} {OUT.stat().st_size} bytes", flush=True)
