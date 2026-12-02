"""Fetch the pinned PseudoDojo UPFs for the QE timing inputs."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import re
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT / "pseudopotentials.json").read_text(encoding="utf-8"))


def verify(symbol: str, payload: bytes, expected: dict) -> None:
    digest = hashlib.sha256(payload).hexdigest()
    if digest != expected["sha256"]:
        raise ValueError(f"{symbol}: SHA-256 mismatch: {digest}")
    header = re.search(rb"<PP_HEADER\b.*?/>" , payload, re.DOTALL)
    if header is None:
        raise ValueError(f"{symbol}: UPF header missing")
    attributes = {
        key.decode(): value.decode().strip()
        for key, value in re.findall(rb'(\w+)="([^"]*)"', header.group())
    }
    if (attributes.get("element") != symbol
            or attributes.get("pseudo_type") != "NC"
            or attributes.get("functional") != "PBE"
            or float(attributes.get("z_valence", "nan")) != expected["z_valence"]):
        raise ValueError(f"{symbol}: unexpected UPF header: {attributes}")


def main() -> None:
    directory = ROOT / "pseudo"
    directory.mkdir(exist_ok=True)
    for symbol, expected in MANIFEST["files"].items():
        target = directory / f"{symbol}.upf"
        if target.exists():
            payload = target.read_bytes()
        else:
            archive = directory / f"{symbol}.upf.gz"
            if archive.exists():
                payload = gzip.decompress(archive.read_bytes())
            else:
                url = f'{MANIFEST["source"]}{symbol}.upf.gz'
                with urlopen(url, timeout=60) as response:
                    payload = gzip.decompress(response.read())
            verify(symbol, payload, expected)
            target.write_bytes(payload)
        verify(symbol, payload, expected)
        print(f"{symbol}: verified {target.name}")


if __name__ == "__main__":
    main()
