"""Review force outliers and derive geometry-only split grouping constraints.

Does not edit the audited benchmark, exclude records, fit normalization, or make
evaluation splits. The policy is frozen in scripts/data_preparation/configs/curation_policy.json.
"""
from collections import Counter, defaultdict
import csv
import hashlib
import importlib.metadata
from itertools import combinations
import json
from math import lcm
from pathlib import Path
import time

import numpy as np
from pymatgen.core import Structure
from pymatgen.analysis.structure_matcher import StructureMatcher

ROOT = Path(__file__).resolve().parents[2]


def load_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def structure(row):
    return Structure(row["cell"], row["atomic_numbers"], row["positions"],
                     coords_are_cartesian=True, to_unit_cell=True)


def closest_contact(s):
    # Includes nonzero periodic images of an atom itself; no fractional rounding
    # approximation, which can give incorrect distances in a skewed lattice.
    radius = 3.0
    while radius <= 24.0:
        i, j, images, distances = s.get_neighbor_list(radius, exclude_self=True)
        if len(distances):
            k = int(np.argmin(distances))
            return {"distance_A": float(distances[k]), "atom_indices": [int(i[k]), int(j[k])],
                    "species": [str(s[int(i[k])].specie), str(s[int(j[k])].specie)],
                    "image": [int(x) for x in images[k]]}
        radius *= 2
    raise ValueError("No periodic contact found within 24 Angstrom")


def force_diagnostics(row, s):
    forces = {f: np.asarray(row["labels"][f]["forces"], dtype=float)
              for f in ["pbe", "r2scan"]}
    denominator = float(np.linalg.norm(forces["pbe"]) * np.linalg.norm(forces["r2scan"]))
    return {"structure_id": row["structure_id"], "source_id": row["source_id"],
            "parent_id": row["parent_id"], "chemical_system": row["chemical_system"],
            "nsites": row["nsites"], "closest_contact": closest_contact(s),
            "max_force_eV_per_A": {f: float(np.linalg.norm(v, axis=1).max()) for f, v in forces.items()},
            "net_force_norm_eV_per_A": {f: float(np.linalg.norm(v.sum(axis=0))) for f, v in forces.items()},
            "cross_fidelity_force_cosine": float(np.sum(forces["pbe"] * forces["r2scan"]) / denominator)
                if denominator else None,
            "max_cross_fidelity_force_difference_eV_per_A": float(np.linalg.norm(
                forces["pbe"] - forces["r2scan"], axis=1).max())}


def make_matcher(settings):
    return StructureMatcher(**settings, primitive_cell=False, scale=False,
                            attempt_supercell=True, allow_subset=False)


def volume_difference(a, b):
    x, y = a.volume / len(a), b.volume / len(b)
    return float(abs(x - y) / min(x, y))


def supercell_matrices(determinant):
    """Enumerate upper Hermite normal forms of the requested positive index."""
    for a in range(1, determinant + 1):
        if determinant % a:
            continue
        for d in range(1, determinant // a + 1):
            if determinant % (a * d):
                continue
            f = determinant // (a * d)
            for b in range(d):
                for c in range(f):
                    for e in range(f):
                        yield [[a, b, c], [0, d, e], [0, 0, f]]


def matching_cells(s, t, matcher, settings):
    """Return matched comparison cells, including unequal cell multiplicities.

    StructureMatcher handles an integer site-count ratio directly. Otherwise,
    enumerate both cells' superlattices at their least-common-multiple size;
    lattice compatibility is a cheap filter before comparing atomic positions.
    """
    if max(len(s), len(t)) % min(len(s), len(t)) == 0:
        return (s, t) if matcher.fit(s, t, symmetric=True, skip_structure_reduction=True) else None
    n = lcm(len(s), len(t))
    left = [s * matrix for matrix in supercell_matrices(n // len(s))]
    right = [t * matrix for matrix in supercell_matrices(n // len(t))]
    for a, b in ((a, b) for a in left for b in right):
        if a.lattice.find_mapping(b.lattice, ltol=settings["ltol"],
                                  atol=settings["angle_tol"], skip_rotation_matrix=True) is None:
            continue
        if matcher.fit(a, b, symmetric=True):
            return a, b
    return None


def parent_groups(rows, matches):
    """Connected components include whole parents, including unmatched siblings."""
    parents = {row["parent_id"]: row["parent_id"] for row in rows}

    def find(parent):
        while parents[parent] != parent:
            parents[parent] = parents[parents[parent]]
            parent = parents[parent]
        return parent

    for match in matches:
        a, b = sorted([find(match["parent_ids"][0]), find(match["parent_ids"][1])])
        parents[b] = a
    mapping = {parent: "curation:" + find(parent) for parent in sorted(parents)}
    groups = defaultdict(list)
    for parent, group in mapping.items():
        groups[group].append(parent)
    counts = Counter(mapping[r["parent_id"]] for r in rows)
    merged = [{"group_id": group, "parent_ids": members, "structures": counts[group]}
              for group, members in sorted(groups.items()) if len(members) > 1]
    return mapping, merged


def main():
    (ROOT / "reports").mkdir(parents=True, exist_ok=True)
    policy = json.loads((ROOT / "scripts/data_preparation/configs/curation_policy.json").read_text())
    structures_path = ROOT / "data/altan_dataset_original/structures.jsonl"
    oracle_path = ROOT / "data/altan_dataset_original/paired_oracle.jsonl"
    rows = load_jsonl(structures_path)
    oracle = load_jsonl(oracle_path)
    by_id = {r["structure_id"]: r for r in oracle}
    if len(oracle) != len(rows) or len(by_id) != len(rows) or set(by_id) != {r["structure_id"] for r in rows}:
        raise ValueError("Geometry/oracle structure IDs disagree")
    for row in rows:
        if row != {k: v for k, v in by_id[row["structure_id"]].items() if k != "labels"}:
            raise ValueError(f"Geometry/oracle mismatch: {row['structure_id']}")
    raw_structures = [structure(r) for r in rows]
    primitive = []
    contacts, flagged = [], []
    start = time.monotonic()
    for row, s in zip(rows, raw_structures):
        p = s.get_primitive_structure(tolerance=policy["primitive_tolerance_A"])
        primitive.append(p.get_reduced_structure(reduction_algo="niggli"))
        contact = closest_contact(s)
        if contact["distance_A"] < policy["contact_review_threshold_A"]:
            contacts.append({"structure_id": row["structure_id"], "source_id": row["source_id"],
                             "parent_id": row["parent_id"], "contact": contact})
        data = by_id[row["structure_id"]]
        if any(np.linalg.norm(data["labels"][f]["forces"], axis=1).max()
               > policy["force_review_threshold_eV_per_A"] for f in ["pbe", "r2scan"]):
            flagged.append(force_diagnostics(data, s))
    print(f"Reviewed {len(rows)} periodic geometries; {len(flagged)} force flags", flush=True)
    # Composition and geometry alone determine the search and all grouping edges.
    buckets = defaultdict(list)
    for i, s in enumerate(primitive):
        buckets[s.composition.reduced_formula].append(i)
    near = make_matcher(policy["near_matcher"])
    tight = make_matcher(policy["tight_matcher"])
    counts = Counter()
    matches = []
    for indices in buckets.values():
        for i, j in combinations(indices, 2):
            a, b = rows[i], rows[j]
            if a["parent_id"] == b["parent_id"]:
                continue
            counts["same_reduced_composition_cross_parent_pairs"] += 1
            s, t = primitive[i], primitive[j]
            dv = volume_difference(s, t)
            if dv > policy["max_relative_volume_per_atom_difference"]:
                continue
            if max(len(s), len(t)) % min(len(s), len(t)):
                counts["noninteger_site_ratio_pairs_common_supercell_screened"] += 1
            counts["matcher_candidates"] += 1
            # symmetric=True requires both directions, avoiding directional-fit
            # edge cases when choosing conservative near-duplicate constraints.
            comparison = matching_cells(s, t, near, policy["near_matcher"])
            if comparison is not None:
                matches.append({"structure_ids": [a["structure_id"], b["structure_id"]],
                    "source_ids": [a["source_id"], b["source_id"]],
                    "parent_ids": [a["parent_id"], b["parent_id"]],
                    "chemical_system": a["chemical_system"],
                    "primitive_nsites": [len(s), len(t)],
                    "comparison_nsites": [len(c) for c in comparison],
                    "relative_volume_per_atom_difference": dv,
                    "tight_match": bool(tight.fit(*comparison, symmetric=True))})
            if counts["matcher_candidates"] % 1000 == 0:
                print(f"Compared {counts['matcher_candidates']} candidates; {len(matches)} matches", flush=True)
    mapping, merged = parent_groups(rows, matches)
    group_counts = Counter(mapping[r["parent_id"]] for r in rows)
    source_hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in [structures_path, oracle_path, ROOT / "scripts/data_preparation/configs/curation_policy.json"]}
    group_manifest = {"policy_version": policy["version"],
        "structures_sha256": source_hashes[str(structures_path.relative_to(ROOT))],
        "parent_to_group": mapping, "merged_groups": merged,
        "excluded_structure_ids": policy["excluded_structure_ids"]}
    write_json(ROOT / "data/altan_dataset_original/curation_groups.json", group_manifest)
    write_json(ROOT / "reports/force_curation_review.json", flagged)
    write_json(ROOT / "reports/short_contact_review.json", contacts)
    write_json(ROOT / "reports/cross_parent_geometry_matches.json", matches)
    summary = {"policy_version": policy["version"], "structures_reviewed": len(rows),
        "original_parents": len(mapping), "split_groups": len(group_counts),
        "force_flagged_structures": len(flagged), "force_flagged_parents": len({r["parent_id"] for r in flagged}),
        "short_contact_flags": len(contacts), "minimum_contact_A": min(
            closest_contact(s)["distance_A"] for s in raw_structures),
        "excluded_structures": len(policy["excluded_structure_ids"]),
        "primitive_reduced_structures": sum(len(s) < len(t) for s, t in zip(primitive, raw_structures)),
        "candidate_counts": dict(counts), "cross_parent_match_pairs": len(matches),
        "tight_match_pairs": sum(m["tight_match"] for m in matches),
        "merged_parent_components": len(merged),
        "parents_in_merged_components": sum(len(g["parent_ids"]) for g in merged),
        "largest_split_group_structures": max(group_counts.values()),
        "software": {name: importlib.metadata.version(name) for name in ["pymatgen", "pymatgen-core", "numpy"]},
        "input_sha256": source_hashes,
        "scope": "Same reduced composition, <=2% volume/atom difference, exact primitive reduction then integer supercell matching or common superlattices at the least-common-multiple atom count; finite tolerances are a leakage screen, not proof of independence.",
        "scf_convergence_independently_verified": False, "splits_created": False}
    write_json(ROOT / "data/altan_dataset_original/curation_summary.json", summary)
    with (ROOT / "reports/curation_group_coverage.csv").open("w", newline="") as stream:
        fields = ["chemical_system", "structures", "parents", "split_groups", "largest_split_group"]
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        for system in sorted({r["chemical_system"] for r in rows}):
            subset = [r for r in rows if r["chemical_system"] == system]
            groups = Counter(mapping[r["parent_id"]] for r in subset)
            writer.writerow({"chemical_system": system, "structures": len(subset),
                "parents": len({r["parent_id"] for r in subset}), "split_groups": len(groups),
                "largest_split_group": max(groups.values())})
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Elapsed seconds: {time.monotonic() - start:.1f}", flush=True)


if __name__ == "__main__":
    main()
