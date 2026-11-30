"""Download a subset of an OpenNeuro dataset (BIDS) from the public S3 bucket.

This is only needed to keep a local copy of the data: make_features.py can also stream
the recordings directly from OpenNeuro.

Example (from the repository root):
    python analysis/download_data.py --dataset ds005385 --n-subjects 10 --session ses-1
"""

import argparse
import os
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

BUCKET = "https://s3.amazonaws.com/openneuro.org"
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
DATA = Path(__file__).resolve().parents[1] / "data"


def list_bucket(prefix, delimiter=None):
    """Return (keys with sizes, common prefixes) under a prefix, following pagination."""
    keys, prefixes, token = [], [], None
    while True:
        params = {"list-type": 2, "prefix": prefix}
        if delimiter:
            params["delimiter"] = delimiter
        if token:
            params["continuation-token"] = token
        with urllib.request.urlopen(f"{BUCKET}?{urllib.parse.urlencode(params)}", timeout=60) as r:
            root = ET.fromstring(r.read())
        keys += [(c.find("s3:Key", NS).text, int(c.find("s3:Size", NS).text)) for c in root.findall("s3:Contents", NS)]
        prefixes += [p.find("s3:Prefix", NS).text for p in root.findall("s3:CommonPrefixes", NS)]
        if root.find("s3:IsTruncated", NS).text != "true":
            return keys, prefixes
        token = root.find("s3:NextContinuationToken", NS).text


def download(key, size, out_dir):
    """Download one file to <out_dir>/<key>, skipping it if it already exists with the same size."""
    dest = Path(out_dir) / key
    if dest.exists() and dest.stat().st_size == size:
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(f"{dest.suffix}.{os.getpid()}.part")  # One per process: HPC shards download the same metadata
    urllib.request.urlretrieve(f"{BUCKET}/{urllib.parse.quote(key)}", tmp)
    tmp.replace(dest)
    return True


def download_metadata(dataset, out_dir):
    """Download the top-level files of a dataset (description, participants, task sidecars)."""
    keys, _ = list_bucket(f"{dataset}/", delimiter="/")
    for key, size in keys:
        name = key.split("/")[-1]
        if name.endswith((".json", ".tsv")) or name.startswith("README"):
            download(key, size, out_dir)
    return Path(out_dir) / dataset


def list_subject_files(dataset, n_subjects=None, session=None):
    """List the files (keys with sizes) of the first N subjects, optionally of some sessions only (one, or a list)."""
    keys, _ = list_bucket(f"{dataset}/sub-")
    subjects = sorted({key.split("/")[1] for key, _ in keys})[:n_subjects]
    keys = [(k, s) for k, s in keys if k.split("/")[1] in subjects]
    if session:
        sessions = [session] if isinstance(session, str) else session
        keys = [(k, s) for k, s in keys if any(f"/{x}/" in k for x in sessions) or k.endswith("_sessions.tsv")]
    return keys, subjects


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="ds005385")
    parser.add_argument("--n-subjects", type=int, default=10, help="Number of subjects (first N in alphabetical order).")
    parser.add_argument("--session", default=None, help="Only download this session (e.g., 'ses-1'). Default: all.")
    parser.add_argument("--out", default=DATA, type=Path, help="Output directory (the dataset is placed in <out>/<dataset>).")
    args = parser.parse_args()

    download_metadata(args.dataset, args.out)
    keys, subjects = list_subject_files(args.dataset, args.n_subjects, args.session)

    total = sum(s for _, s in keys)
    print(f"{len(subjects)} subjects, {len(keys)} files, {total / 1e6:.0f} MB")
    for i, (key, size) in enumerate(keys, 1):
        if download(key, size, args.out):
            print(f"[{i}/{len(keys)}] {key}")
    print(f"Done: {args.out / args.dataset}")


if __name__ == "__main__":
    main()
