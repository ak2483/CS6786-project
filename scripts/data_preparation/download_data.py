"""Download the pinned audit inputs and verify every byte against the lock file."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(source):
    for entry in source["files"]:
        path = ROOT / "data/raw" / source["key"] / entry["path"]
        if not path.is_file() or path.stat().st_size != entry["bytes"]:
            raise ValueError(f"Missing or incorrect size: {path}")
        if sha256(path) != entry["sha256"]:
            raise ValueError(f"Checksum mismatch: {path}")


def main():
    lock = json.loads((ROOT / "scripts/data_preparation/configs/sources.lock.json").read_text())
    env = dict(os.environ, HF_HOME=str(ROOT / "data/raw/.hf"))
    for source in lock["sources"]:
        subprocess.run(
            [str(Path(sys.executable).with_name("hf")), "download", source["repo_id"],
             *[entry["path"] for entry in source["files"]], "--repo-type", "dataset",
             "--revision", source["revision"], "--local-dir",
             str(ROOT / "data/raw" / source["key"])],
            env=env, check=True,
        )
        verify(source)
        print(f"Verified {source['key']}", flush=True)


if __name__ == "__main__":
    main()
