"""Freeze geometry-only, group-disjoint evaluation splits; never read labels."""
from collections import Counter, defaultdict
import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ("acquisition_pool", "validation", "test")


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def largest_remainder(n, ratios):
    raw = np.array([ratios[s] for s in SPLITS]) * n
    if not np.isclose(sum(ratios.values()), 1) or np.any(raw <= 0):
        raise ValueError("Ratios must be positive and sum to one")
    counts = np.floor(raw).astype(int)
    order = sorted(range(3), key=lambda i: (-(raw[i] - counts[i]), i))
    for i in order[:n - int(counts.sum())]:
        counts[i] += 1
    return dict(zip(SPLITS, counts.tolist()))


def validate_manifest(rows, curation, manifest):
    by_id = {r["structure_id"]: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate structure IDs")
    excluded = set(curation["excluded_structure_ids"])
    if not excluded <= by_id.keys():
        raise ValueError("Unknown excluded structures")
    expected = by_id.keys() - excluded
    seen = set()
    parent_splits, group_splits = defaultdict(set), defaultdict(set)
    system_counts = {}
    for split in SPLITS:
        ids = manifest["splits"][split]
        if len(ids) != len(set(ids)) or seen.intersection(ids) or not set(ids) <= expected:
            raise ValueError("Overlapping, duplicated or unknown split structure IDs")
        seen.update(ids)
        counts = Counter()
        for sid in ids:
            row = by_id[sid]
            parent = row["parent_id"]
            group = curation["parent_to_group"][parent]
            parent_splits[parent].add(split)
            group_splits[group].add(split)
            if manifest["group_to_split"].get(group) != split:
                raise ValueError("Group assignment disagrees with structure split")
            counts[row["chemical_system"]] += 1
        if set(counts) != {by_id[sid]["chemical_system"] for sid in expected}:
            raise ValueError("A chemical system is absent from a split")
        system_counts[split] = dict(counts)
        if len(ids) != manifest["target_counts"][split]:
            raise ValueError("Global split counts do not match policy targets")
    if seen != expected or any(len(v) != 1 for v in parent_splits.values()) or any(len(v) != 1 for v in group_splits.values()):
        raise ValueError("Missing structures or parent/group leakage")
    if set(manifest["group_to_split"]) != set(group_splits):
        raise ValueError("Unexpected or missing group assignments")
    return system_counts


def assign_groups(rows, curation, policy):
    excluded = set(curation["excluded_structure_ids"])
    groups = defaultdict(list)
    for row in rows:
        if row["structure_id"] not in excluded:
            groups[curation["parent_to_group"][row["parent_id"]]].append(row)
    group_ids = sorted(groups)
    systems = sorted({r["chemical_system"] for values in groups.values() for r in values})
    if any(len({r["chemical_system"] for r in values}) != 1 for values in groups.values()):
        raise ValueError("A curation group unexpectedly spans chemical systems")
    buckets = defaultdict(list)
    for g in group_ids:
        buckets[(groups[g][0]["chemical_system"], len(groups[g]))].append(g)
    bucket_keys = sorted(buckets)
    counts = np.array([key[1] for key in bucket_keys])
    capacities = np.array([len(buckets[key]) for key in bucket_keys])
    group_system = [key[0] for key in bucket_keys]
    ng = len(bucket_keys)
    targets = largest_remainder(int(counts @ capacities), policy["ratios"])
    # One integer count per exchangeable bucket and split; one deviation variable
    # per system/split for structure counts and for group counts.
    ns = len(systems)
    nx = ng * 3
    nv = nx + ns * 3 * 2
    objective = np.zeros(nv)
    coefficients, lower, upper = [], [], []

    def constraint(values, lo=-np.inf, hi=np.inf):
        coefficients.append(values)
        lower.append(lo)
        upper.append(hi)

    for g in range(ng):
        constraint({g * 3 + s: 1 for s in range(3)}, int(capacities[g]), int(capacities[g]))
    for s, split in enumerate(SPLITS):
        constraint({g * 3 + s: int(counts[g]) for g in range(ng)}, targets[split], targets[split])
    for k, system in enumerate(systems):
        indices = [g for g in range(ng) if group_system[g] == system]
        if sum(capacities[g] for g in indices) < 3:
            raise ValueError(f"{system} has fewer than three independent groups")
        for s, split in enumerate(SPLITS):
            constraint({g * 3 + s: 1 for g in indices}, 1, np.inf)
            for kind in range(2):
                weights = {g * 3 + s: int(counts[g]) if kind == 0 else 1 for g in indices}
                total = sum(weights[g * 3 + s] * capacities[g] for g in indices)
                target = policy["ratios"][split] * total
                d = nx + kind * ns * 3 + k * 3 + s
                objective[d] = (1 if kind == 0 else policy["group_balance_weight"]) / total
                constraint(weights | {d: -1}, hi=target)
                constraint({key: -value for key, value in weights.items()} | {d: -1}, hi=-target)
    matrix = lil_matrix((len(coefficients), nv))
    for i, values in enumerate(coefficients):
        for j, value in values.items():
            matrix[i, j] = value
    bounds = Bounds(np.zeros(nv), np.r_[np.repeat(capacities, 3), np.full(nv - nx, np.inf)])
    result = milp(objective, integrality=np.r_[np.ones(nx), np.zeros(nv - nx)],
        bounds=bounds, constraints=LinearConstraint(matrix.tocsr(), lower, upper),
        options={"mip_rel_gap": policy["solver_relative_gap"]})
    if result.x is None or result.status != 0:
        raise RuntimeError(f"No feasible group assignment: {result.message}")
    assignment = np.rint(result.x[:nx]).astype(int).reshape(ng, 3)
    if not np.all(assignment.sum(axis=1) == capacities):
        raise RuntimeError("Solver did not return integral group assignments")
    rng = np.random.default_rng(policy["tie_break_seed"])
    group_to_split = {}
    for k, key in enumerate(bucket_keys):
        members = list(rng.permutation(buckets[key]))
        offset = 0
        for s, split in enumerate(SPLITS):
            for g in members[offset:offset + assignment[k, s]]:
                group_to_split[str(g)] = split
            offset += assignment[k, s]
    split_ids = {split: sorted(r["structure_id"] for g in group_ids
                    if group_to_split[g] == split for r in groups[g]) for split in SPLITS}
    manifest = {"policy_version": policy["version"], "target_counts": targets,
                "group_to_split": group_to_split, "splits": split_ids}
    validate_manifest(rows, curation, manifest)
    diagnostics = {"status": int(result.status), "message": str(result.message),
                   "objective": float(result.fun), "mip_gap": float(result.mip_gap),
                   "optimality_proven": float(result.mip_gap) == 0,
                   "requested_relative_gap": policy["solver_relative_gap"],
                   "node_count": int(result.mip_node_count)}
    return manifest, diagnostics


def main():
    (ROOT / "reports").mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regenerate", action="store_true", help="Explicitly replace a frozen split")
    args = parser.parse_args()
    paths = {"structures": ROOT / "data/altan_dataset_original/structures.jsonl",
             "curation_groups": ROOT / "data/altan_dataset_original/curation_groups.json",
             "split_policy": ROOT / "scripts/data_preparation/configs/split_policy.json"}
    curation, policy = read_json(paths["curation_groups"]), read_json(paths["split_policy"])
    if sha256(paths["structures"]) != curation["structures_sha256"]:
        raise ValueError("Curation groups belong to a different structure file")
    with paths["structures"].open() as stream:
        rows = [json.loads(line) for line in stream]
    output = ROOT / "data/altan_dataset_original/split_manifest.json"
    if output.exists() and not args.regenerate:
        existing = read_json(output)
        if existing["input_sha256"] != {key: sha256(path) for key, path in paths.items()}:
            raise ValueError("Frozen split inputs changed; review the change and use --regenerate explicitly")
        validate_manifest(rows, curation, existing)
        print("Frozen split validated; use --regenerate only to intentionally replace it.")
        return
    manifest, solver = assign_groups(rows, curation, policy)
    manifest["input_sha256"] = {key: sha256(path) for key, path in paths.items()}
    manifest["fidelities"] = ["pbe", "r2scan"]
    manifest["seed"] = policy["tie_break_seed"]
    manifest["software"] = {k: importlib.metadata.version(k) for k in ["scipy", "numpy"]}
    manifest["solver"] = solver
    write_json(output, manifest)
    by_id = {r["structure_id"]: r for r in rows}
    coverage = []
    for system in sorted({r["chemical_system"] for r in rows}):
        for split in SPLITS:
            selected = [by_id[sid] for sid in manifest["splits"][split] if by_id[sid]["chemical_system"] == system]
            n = sum(r["chemical_system"] == system for r in rows)
            coverage.append({"chemical_system": system, "split": split, "structures": len(selected),
                "system_fraction": len(selected) / n,
                "parents": len({r["parent_id"] for r in selected}),
                "groups": len({curation["parent_to_group"][r["parent_id"]] for r in selected})})
    with (ROOT / "reports/split_coverage.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(coverage[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(coverage)
    summary = {"structure_counts": {s: len(manifest["splits"][s]) for s in SPLITS},
        "structure_fractions": {s: len(manifest["splits"][s]) / sum(manifest["target_counts"].values()) for s in SPLITS},
        "group_counts": dict(Counter(manifest["group_to_split"].values())),
        "parent_counts": {s: len({by_id[sid]["parent_id"] for sid in manifest["splits"][s]}) for s in SPLITS},
        "all_systems_in_all_splits": True, "parent_overlap": 0, "curation_group_overlap": 0,
        "structure_overlap": 0, "labels_read": False, "normalization_fitted": False,
        "solver": solver, "seed": policy["tie_break_seed"]}
    write_json(ROOT / "reports/split_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
