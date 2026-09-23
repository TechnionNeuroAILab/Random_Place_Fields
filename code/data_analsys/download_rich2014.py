"""Download the Rich et al. 2014 (CRCNS hc-31) preprocessed file.

The hello-world notes point at https://download.crcns.org/hc-31 (login required).
The same files are in the public AWS Open Data bucket ``crcnsarchive``.

Default target: ``data/data_science/resSave.mat`` (~159 MB). The raw Neuralynx
archive is ~8.4 GB and is not downloaded.

    python code/data_analsys/download_rich2014.py
"""

from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from load_data import project_root

BUCKET = "crcnsarchive"
REGION = "us-west-2"
PREFIX = "hc-31/live"
FILES = {
    "resSave.mat": f"{PREFIX}/data/resSave.mat",
    "resSave_readme.txt": f"{PREFIX}/data/resSave_readme.txt",
    "example_script.m": f"{PREFIX}/data/example_script.m",
    "crcns_hc-31_data_description.pdf": f"{PREFIX}/docs/crcns_hc-31_data_description.pdf",
}
RESSAVE_BYTES = 166_776_971


def science_data_dir(root: str | None = None) -> str:
    return os.path.join(root or project_root(), "data", "data_science")


def ressave_path(root: str | None = None) -> str:
    return os.path.join(science_data_dir(root), "resSave.mat")


def _file_ok(path: str, expected_bytes: int | None = None) -> bool:
    if not os.path.isfile(path):
        return False
    size = os.path.getsize(path)
    if expected_bytes is not None and size < 0.99 * expected_bytes:
        return False
    return size > 0


def _download_boto3(key: str, dest: str) -> None:
    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config

    client = boto3.client(
        "s3",
        region_name=REGION,
        config=Config(signature_version=UNSIGNED),
    )
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    print(f"  downloading s3://{BUCKET}/{key}")
    client.download_file(BUCKET, key, dest)


def _download_url(key: str, dest: str) -> None:
    from urllib.request import urlretrieve

    url = f"https://{BUCKET}.s3.{REGION}.amazonaws.com/{key}"
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    print(f"  downloading {url}")
    urlretrieve(url, dest)


def download_file(key: str, dest: str) -> None:
    try:
        _download_boto3(key, dest)
    except Exception as exc:
        print(f"  boto3 failed ({exc}); trying HTTPS")
        _download_url(key, dest)


def ensure_resSave(root: str | None = None, extras: bool = True) -> str:
    """Download resSave.mat if missing; return its path."""
    folder = science_data_dir(root)
    os.makedirs(folder, exist_ok=True)
    dest = os.path.join(folder, "resSave.mat")
    if _file_ok(dest, RESSAVE_BYTES):
        print(f"Already present: {dest}")
    else:
        download_file(FILES["resSave.mat"], dest)
        if not _file_ok(dest, RESSAVE_BYTES):
            raise RuntimeError(f"Download incomplete: {dest} ({os.path.getsize(dest) if os.path.isfile(dest) else 0} bytes)")
        print(f"  saved {dest} ({os.path.getsize(dest)} bytes)")

    if extras:
        for name, key in FILES.items():
            if name == "resSave.mat":
                continue
            path = os.path.join(folder, name)
            if _file_ok(path):
                continue
            try:
                download_file(key, path)
            except Exception as exc:
                print(f"  skipped {name}: {exc}")
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description="Download CRCNS hc-31 resSave.mat")
    parser.add_argument("--root", type=str, default="", help="Project root (default: inferred)")
    parser.add_argument("--no-extras", action="store_true", help="Skip readme / docs")
    args = parser.parse_args()
    root = os.path.abspath(args.root) if args.root else project_root()
    path = ensure_resSave(root=root, extras=not args.no_extras)
    print(f"Ready: {path}")


if __name__ == "__main__":
    main()
