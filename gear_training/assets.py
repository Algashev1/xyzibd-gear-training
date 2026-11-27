"""Fetch the CAD and initial weights from their published locations."""
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
DOWNLOADS = ROOT / "downloads"
RELEASE = "https://github.com/ultralytics/assets/releases/download/v8.3.0/"
ASSETS = {
    "xyzibd_models.zip": (
        "https://huggingface.co/datasets/bop-benchmark/xyzibd/resolve/main/xyzibd_models.zip",
        "5ca56d98177c1ec3d083de661449dd0f532554a7af61fb18524730d2a6da7fc9",
    ),
    "yolo11n.pt": (RELEASE + "yolo11n.pt", "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"),
    "yolo11n-pose.pt": (RELEASE + "yolo11n-pose.pt", "869e83fcdffdc7371fa4e34cd8e51c838cc729571d1635e5141e3075e9319dc0"),
}


def checksum(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def ensure_asset(name):
    url, expected = ASSETS[name]
    path = DOWNLOADS / name
    if path.is_file() and checksum(path) == expected:
        return path
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {name}", flush=True)
    with NamedTemporaryFile(dir=DOWNLOADS, suffix=".tmp", delete=False) as dest:
        pending = Path(dest.name)
    try:
        with urlopen(url, timeout=60) as response, pending.open("wb") as dest:
            for chunk in iter(lambda: response.read(1024 * 1024), b""):
                dest.write(chunk)
        if checksum(pending) != expected:
            raise ValueError(f"Unexpected SHA-256 for {name}. Supply the checked file with the CLI input option.")
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
    return path
