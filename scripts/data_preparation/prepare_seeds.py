"""Prepare shared initial seed manifests without reading energy or force labels."""
from collections import Counter, defaultdict
import json
import random

from prepare_splits import ROOT, read_json, sha256, validate_manifest, write_json


def sample_seed(rows, curation, split, count, seed):
    pool = set(split["splits"]["acquisition_pool"])
    systems = defaultdict(list)
    for row in sorted(rows, key=lambda r: r["structure_id"]):
        if row["structure_id"] in pool:
            systems[row["chemical_system"]].append(row)
    if count < len(systems) or count > len(pool):
        raise ValueError("Seed size cannot cover all systems or exceeds pool")
    capacities = {system: len(values) - 1 for system, values in systems.items()}
    remaining = count - len(systems)
    total = sum(capacities.values())
    raw = {s: remaining * capacity / total if total else 0 for s, capacity in capacities.items()}
    quotas = {s: 1 + int(value) for s, value in raw.items()}
    remainder = count - sum(quotas.values())
    for system in sorted(raw, key=lambda s: (-(raw[s] - int(raw[s])), s))[:remainder]:
        quotas[system] += 1
    rng = random.Random(seed)
    selected = []
    for system in sorted(systems):
        groups = defaultdict(list)
        for row in systems[system]:
            groups[curation["parent_to_group"][row["parent_id"]]].append(row["structure_id"])
        group_ids = sorted(groups)
        rng.shuffle(group_ids)
        chosen = [rng.choice(groups[g]) for g in group_ids[:quotas[system]]]
        extras = sorted(r["structure_id"] for r in systems[system] if r["structure_id"] not in chosen)
        chosen += rng.sample(extras, quotas[system] - len(chosen))
        selected.extend(chosen)
    selected.sort()
    if len(selected) != count or len(set(selected)) != count or not set(selected) <= pool:
        raise ValueError("Invalid seed selection")
    return selected


def main():
    (ROOT / "reports").mkdir(parents=True, exist_ok=True)
    paths = {"structures": ROOT / "data/altan_dataset_original/structures.jsonl",
             "curation_groups": ROOT / "data/altan_dataset_original/curation_groups.json",
             "split_manifest": ROOT / "data/altan_dataset_original/split_manifest.json",
             "seed_policy": ROOT / "scripts/data_preparation/configs/seed_policy.json"}
    with paths["structures"].open() as stream:
        rows = [json.loads(line) for line in stream]
    curation, split = read_json(paths["curation_groups"]), read_json(paths["split_manifest"])
    validate_manifest(rows, curation, split)
    for key in ["structures", "curation_groups"]:
        if sha256(paths[key]) != split["input_sha256"][key]:
            raise ValueError("Split inputs changed")
    policy = read_json(paths["seed_policy"])
    runs, diagnostics = [], []
    by_id = {row["structure_id"]: row for row in rows}
    for index, seed in enumerate(policy["random_seeds"]):
        selected = sample_seed(rows, curation, split, policy["structures_per_run"], seed)
        runs.append({"run_id": f"run_{index}", "random_seed": seed, "structure_ids": selected,
                     "initial_fidelities": ["pbe", "r2scan"]})
        diagnostics.append({"run_id": f"run_{index}", "structures": len(selected),
            "systems": dict(Counter(by_id[sid]["chemical_system"] for sid in selected)),
            "parents": len({by_id[sid]["parent_id"] for sid in selected}),
            "curation_groups": len({curation["parent_to_group"][by_id[sid]["parent_id"]] for sid in selected}),
            "initial_label_queries": 2 * len(selected),
            "initial_cost_by_r2scan_cost": {str(cost): len(selected) * (1 + cost) for cost in [2, 5, 10]}})
    manifest = {"policy_version": policy["version"], "input_sha256": {k: sha256(v) for k, v in paths.items()},
                "runs": runs, "labels_read": False}
    write_json(ROOT / "data/altan_dataset_original/seed_manifest.json", manifest)
    write_json(ROOT / "reports/seed_summary.json", diagnostics)
    print(json.dumps(diagnostics, indent=2))


if __name__ == "__main__":
    main()
