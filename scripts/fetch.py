"""Fetch the pinned public code, training table, logged frames and model weights."""

import argparse
import hashlib
import subprocess
import tarfile
import tempfile
from pathlib import Path

UPSTREAM = "279e3715e70cd8f33c57ce647973499fa64acb57"
ARCHIVE = f"https://codeload.github.com/gcsarker/vlm_nav/tar.gz/{UPSTREAM}"
DEPTH_REV = "03876f8651c73a60fe4c2c48294e09fcb6838fcf"
WEIGHTS = "depth_anything_v2_vits.pth"
DEPTH_URL = (
    f"https://huggingface.co/depth-anything/Depth-Anything-V2-Small/resolve/{DEPTH_REV}/{WEIGHTS}"
)
# The model publisher's LFS object ID. A cached partial download cannot be used by torch.
DEPTH_SHA256 = "715fade13be8f229f8a70cc02066f656f2423a59effd0579197bbf57860e1378"


def download(url, dest):
    print(f"Fetching {url}", flush=True)
    subprocess.run(["curl", "-fsSL", "--retry", "2", "-o", str(dest), url], check=True)


def prepare(cache, include_depth=True):
    cache.mkdir(parents=True, exist_ok=True)
    source = cache / "upstream"
    weights = cache / WEIGHTS
    with tempfile.TemporaryDirectory(dir=cache) as temp:
        tmp = Path(temp)
        if not source.exists():
            archive = tmp / "source.tar.gz"
            download(ARCHIVE, archive)
            with tarfile.open(archive) as tar:
                tar.extractall(tmp, filter="data")
            (tmp / f"vlm_nav-{UPSTREAM}").rename(source)
        if include_depth:
            model = weights if weights.exists() else tmp / WEIGHTS
            if model != weights:
                download(DEPTH_URL, model)
            with model.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != DEPTH_SHA256:
                    raise ValueError(f"Unexpected Depth Anything V2 weights at {model}")
            if model != weights:
                model.rename(weights)
    return source, weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--no-depth", action="store_true", help="Skip the 99 MB depth weights")
    args = parser.parse_args()
    prepare(args.cache, not args.no_depth)
