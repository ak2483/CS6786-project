"""Partition canonical reference labels for separate acquisition/evaluation access."""
import json
from pathlib import Path

from prepare_splits import ROOT, SPLITS, read_json, sha256, write_json


def main():
    processed = ROOT / "data/altan_dataset_original"
    source = processed / "paired_oracle.jsonl"
    split_path = processed / "split_manifest.json"
    split = read_json(split_path)
    summary = read_json(processed / "curation_summary.json")
    hashes = [digest for name, digest in summary["input_sha256"].items()
              if Path(name).name == "paired_oracle.jsonl"]
    if len(hashes) != 1:
        raise ValueError("Curation summary must identify one canonical oracle hash")
    expected = hashes[0]
    if sha256(source) != expected:
        raise ValueError("Canonical labels changed since curation")
    with source.open() as stream:
        labels = {row["structure_id"]: row["labels"] for row in map(json.loads, stream)}
    wanted = set(sid for ids in split["splits"].values() for sid in ids)
    if wanted != labels.keys() - set(read_json(processed / "curation_groups.json")["excluded_structure_ids"]):
        raise ValueError("Split/reference structure IDs disagree")
    directory = processed / "labels"
    directory.mkdir(exist_ok=True)
    stores = {}
    for partition in SPLITS:
        path = directory / f"{partition}.jsonl"
        with path.open("w") as stream:
            for sid in sorted(split["splits"][partition]):
                stream.write(json.dumps({"structure_id": sid, "labels": labels[sid]},
                                        sort_keys=True, allow_nan=False) + "\n")
        stores[partition] = {"path": str(path.relative_to(ROOT)), "sha256": sha256(path),
                             "structures": len(split["splits"][partition])}
    write_json(processed / "label_store_manifest.json", {
        "version": "1", "canonical_oracle_sha256": expected,
        "split_manifest_sha256": sha256(split_path), "stores": stores})
    print("Partitioned label stores: " + ", ".join(f"{key}={value['structures']}" for key, value in stores.items()))


if __name__ == "__main__":
    main()
