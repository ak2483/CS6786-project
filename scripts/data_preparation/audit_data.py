"""Audit the proposed paired MatPES binary-oxide benchmark. No split or fitting.

Run with .venv/bin/python scripts/data_preparation/audit_data.py from any working directory.
Labels in data/altan_dataset_original are the offline oracle, not a learner-facing dataset.
"""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from download_data import ROOT, verify

ELEMENTS = "Li Na K Mg Ca Al Si Ti Zr Hf Zn Ga In Sn Ge".split()
ALLOWED = set(ELEMENTS)
GEOMETRY_ATOL = 1e-8  # Angstrom; strict ordered Cartesian comparison, no alignment.
ENERGY_ATOL = 5e-7  # ColabFit rounds total energies to six decimal places.
COLUMNS = ["property_id", "property_hash", "configuration_id", "structure_hash",
           "elements", "chemical_formula_reduced", "nsites", "atomic_numbers",
           "cell", "positions", "pbc", "names", "metadata", "method", "energy",
           "atomic_forces", "has_forces"]


def selected(elements):
    species = set(elements)
    return len(species) == 2 and "O" in species and len(species & ALLOWED) == 1


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def write_jsonl(path, rows):
    with path.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")


def load_subset(fidelity):
    path = ROOT / "data/raw" / fidelity / "co/co_0.parquet"
    parquet = pq.ParquetFile(path)
    rows = []
    for batch in parquet.iter_batches(batch_size=8192, columns=COLUMNS):
        mask = pa.array([selected(e) for e in batch.column("elements").to_pylist()])
        for row in batch.filter(mask).to_pylist():
            metadata = json.loads(row.pop("metadata"))
            names = row["names"]
            prefix = f"MatPES-{'PBE' if fidelity == 'pbe' else 'R2SCAN'}-2025.2__"
            if len(names) != 1 or not names[0].startswith(prefix):
                raise ValueError(f"Unexpected source names: {names}")
            row["source_id"] = names[0][len(prefix):]
            if row["source_id"] != metadata["matpes_id"]:
                raise ValueError(f"Source/metadata ID disagreement: {names}")
            row["provenance"] = metadata.get("provenance", {})
            row["parent_id"] = row["provenance"].get("original_mp_id")
            row["chemical_system"] = next(e for e in row["elements"] if e != "O") + "-O"
            rows.append(row)
    return rows, parquet.metadata.num_rows


def geometry_equal(a, b):
    return (a["atomic_numbers"] == b["atomic_numbers"] and a["pbc"] == b["pbc"]
            and a["nsites"] == b["nsites"]
            and all(np.asarray(a[k]).shape == np.asarray(b[k]).shape
                    and np.allclose(a[k], b[k], atol=GEOMETRY_ATOL, rtol=0)
                    for k in ["cell", "positions"]))


def invalid_reasons(row, fidelity):
    issues = []
    n = row["nsites"]
    expected_method = "DFT-PBE" if fidelity == "pbe" else "DFT-R2SCAN"
    if row["method"] != expected_method:
        issues.append("wrong_method")
    for key, shape in [("cell", (3, 3)), ("positions", (n, 3)),
                       ("atomic_forces", (n, 3)), ("energy", ())]:
        array = np.asarray(row[key], dtype=float)
        if array.shape != shape or not np.isfinite(array).all():
            issues.append(f"invalid_{key}")
    if len(row["atomic_numbers"]) != n or n < 1:
        issues.append("invalid_species_count")
    if row["pbc"] != [True, True, True] or not row["has_forces"]:
        issues.append("missing_periodicity_or_forces")
    if np.asarray(row["cell"]).shape == (3, 3) and abs(np.linalg.det(row["cell"])) < 1e-10:
        issues.append("singular_cell")
    if not row["parent_id"]:
        issues.append("missing_parent")
    return issues


def group_records(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["source_id"], row["structure_hash"])].append(row)
    return groups


def duplicate_stats(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["structure_hash"]].append(row)
    return {"distinct_structure_hashes": len(groups),
            "extra_records": sum(len(v) - 1 for v in groups.values()),
            "conflicting_label_hashes": [key for key, values in groups.items()
                if len({v["property_hash"] for v in values}) > 1]}


def verify_original(pbe):
    """Check all selected PBE source records, including the unpaired ones."""
    expected = {r["source_id"]: r for r in pbe}
    if len(expected) != len(pbe):
        raise ValueError("Multiple PBE records per source ID need adjudication")
    found, issues = Counter(), []
    path = ROOT / "data/raw/original/MatPES-PBE-2025.2.jsonl"
    with path.open() as stream:
        for line in stream:
            original = json.loads(line)
            source_id = original["matpes_id"]
            if source_id not in expected:
                continue
            found[source_id] += 1
            row = expected[source_id]
            structure = original["structure"]
            original_geometry = {
                "cell": structure["lattice"]["matrix"],
                "positions": [s["xyz"] for s in structure["sites"]],
                "pbc": structure["lattice"]["pbc"], "nsites": original["nsites"],
                # Compare ordered species directly, without an external periodic table.
                "atomic_numbers": row["atomic_numbers"],
            }
            species_match = all(
                len(site["species"]) == 1 and site["species"][0]["occu"] == 1
                and site["species"][0]["element"] == site["label"]
                for site in structure["sites"])
            # positions/species alignment is checked against original element labels below.
            symbols = {8: "O", 3: "Li", 11: "Na", 19: "K", 12: "Mg", 20: "Ca",
                       13: "Al", 14: "Si", 22: "Ti", 40: "Zr", 72: "Hf", 30: "Zn",
                       31: "Ga", 49: "In", 50: "Sn", 32: "Ge"}
            species_match &= [symbols[z] for z in row["atomic_numbers"]] == [
                s["label"] for s in structure["sites"]]
            if (not species_match or not geometry_equal(row, original_geometry)
                    or row["provenance"] != original["provenance"]
                    or abs(row["energy"] - original["energy"]) > ENERGY_ATOL
                    or not np.allclose(row["atomic_forces"], original["forces"],
                                       atol=1e-8, rtol=0)):
                issues.append(source_id)
    missing = sorted(set(expected) - found.keys())
    duplicates = sorted(k for k, v in found.items() if v != 1)
    if missing or duplicates or issues:
        raise ValueError(f"Original PBE verification failed: {missing=}, {duplicates=}, {issues=}")
    return len(found)


def distribution(values):
    array = np.asarray(values, dtype=float)
    return dict(zip(["min", "p50", "p95", "max"], np.quantile(array, [0, .5, .95, 1]).tolist()))


def main():
    lock = json.loads((ROOT / "scripts/data_preparation/configs/sources.lock.json").read_text())
    for source in lock["sources"]:
        verify(source)
    print("Input checksums verified", flush=True)
    pbe, pbe_total = load_subset("pbe")
    r2scan, r2scan_total = load_subset("r2scan")
    print(f"Filtered records: PBE={len(pbe)}, r2SCAN={len(r2scan)}", flush=True)
    indexed = {"pbe": group_records(pbe), "r2scan": group_records(r2scan)}
    common = sorted(indexed["pbe"].keys() & indexed["r2scan"].keys())
    paired, excluded = [], []
    seen_hashes = set()
    for key in common:
        low, high = indexed["pbe"][key], indexed["r2scan"][key]
        if len(low) != 1 or len(high) != 1:
            excluded.append({"source_id": key[0], "reasons": ["ambiguous_match"]})
            continue
        low, high = low[0], high[0]
        reasons = ([f"pbe:{r}" for r in invalid_reasons(low, "pbe")]
                   + [f"r2scan:{r}" for r in invalid_reasons(high, "r2scan")])
        if not geometry_equal(low, high):
            reasons.append("ordered_geometry_mismatch")
        if low["provenance"] != high["provenance"]:
            reasons.append("provenance_mismatch")
        if key[1] in seen_hashes:
            reasons.append("duplicate_structure_requires_adjudication")
        if reasons:
            excluded.append({"source_id": key[0], "structure_hash": key[1], "reasons": reasons})
            continue
        seen_hashes.add(key[1])
        paired.append({"structure_id": key[1], "source_id": key[0],
                       "chemical_system": low["chemical_system"],
                       "formula": low["chemical_formula_reduced"],
                       "parent_id": low["parent_id"], "provenance": low["provenance"],
                       "nsites": low["nsites"], "atomic_numbers": low["atomic_numbers"],
                       "cell": low["cell"], "positions": low["positions"], "pbc": low["pbc"],
                       "labels": {f: {"energy": r["energy"], "forces": r["atomic_forces"],
                                      "property_id": r["property_id"]}
                                  for f, r in [("pbe", low), ("r2scan", high)]}})
    print(f"Matched keys={len(common)}, valid unique pairs={len(paired)}", flush=True)
    original_verified = verify_original(pbe)
    print(f"Verified {original_verified} selected PBE records against original release", flush=True)
    processed, reports = ROOT / "data/altan_dataset_original", ROOT / "reports"
    processed.mkdir(exist_ok=True, parents=True)
    reports.mkdir(exist_ok=True, parents=True)
    write_jsonl(processed / "paired_oracle.jsonl", paired)
    write_jsonl(processed / "structures.jsonl", [
        {k: v for k, v in row.items() if k != "labels"} for row in paired])
    write_json(reports / "excluded_pairs.json", excluded)
    unmatched = {}
    for fidelity, other in [("pbe", "r2scan"), ("r2scan", "pbe")]:
        keys = sorted(indexed[fidelity].keys() - indexed[other].keys())
        other_ids = {key[0] for key in indexed[other]}
        other_hashes = {key[1] for key in indexed[other]}
        unmatched[fidelity] = [{"source_id": k[0], "structure_hash": k[1],
                               "chemical_system": indexed[fidelity][k][0]["chemical_system"],
                               "other_fidelity_has_source_id": k[0] in other_ids,
                               "other_fidelity_has_structure_hash": k[1] in other_hashes}
                              for k in keys]
    write_json(reports / "unmatched_records.json", unmatched)
    by_system = []
    parent_inventory = []
    for element in ELEMENTS:
        system = element + "-O"
        subset = [r for r in paired if r["chemical_system"] == system]
        counts = Counter(r["parent_id"] for r in subset)
        by_system.append({"chemical_system": system,
            "pbe_records": sum(r["chemical_system"] == system for r in pbe),
            "r2scan_records": sum(r["chemical_system"] == system for r in r2scan),
            "valid_pairs": len(subset), "parents": len(counts),
            "formulas": len({r["formula"] for r in subset}),
            "min_atoms": min((r["nsites"] for r in subset), default=0),
            "max_atoms": max((r["nsites"] for r in subset), default=0),
            "largest_parent": max(counts.values(), default=0),
            "largest_parent_fraction": max(counts.values(), default=0) / len(subset) if subset else 0})
        for parent, count in sorted(counts.items()):
            parent_inventory.append({"chemical_system": system, "parent_id": parent,
                                     "paired_structures": count})
    for name, rows in [("systems.csv", by_system), ("parents.csv", parent_inventory)]:
        with (reports / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    force_norms = {f: [float(np.linalg.norm(row["labels"][f]["forces"], axis=1).max())
                       for row in paired] for f in ["pbe", "r2scan"]}
    # Diagnostic threshold only: no large forces are automatically excluded.
    flagged = [{"source_id": row["source_id"], "chemical_system": row["chemical_system"],
                "max_force_eV_per_A": {f: force_norms[f][i] for f in force_norms}}
               for i, row in enumerate(paired) if any(force_norms[f][i] > 20 for f in force_norms)]
    write_json(reports / "large_force_flags.json", flagged)
    summary = {"release": "2025.2", "preliminary_proposal_count": 2496,
        "total_source_rows": {"pbe": pbe_total, "r2scan": r2scan_total},
        "filtered_rows": {"pbe": len(pbe), "r2scan": len(r2scan)},
        "duplicates": {"pbe": duplicate_stats(pbe), "r2scan": duplicate_stats(r2scan)},
        "matched_source_and_hash_keys": len(common), "valid_unique_pairs": len(paired),
        "reproduces_proposal_count": len(paired) == 2496,
        "excluded_pairs": len(excluded),
        "unmatched": {k: len(v) for k, v in unmatched.items()},
        "independent_parent_groups": len({r["parent_id"] for r in paired}),
        "original_pbe_records_verified": original_verified,
        "geometry_atol_A": GEOMETRY_ATOL, "energy_rounding_atol_eV": ENERGY_ATOL,
        "units": {"energy": "eV (total)", "forces": "eV/Angstrom", "positions": "Angstrom"},
        "units_source": "https://colabfit.org/docs/configuration_schema",
        "max_atom_force_norm_eV_per_A": {f: distribution(v) for f, v in force_norms.items()},
        "energy_delta_r2scan_minus_pbe_eV_per_atom": distribution([
            (r["labels"]["r2scan"]["energy"] - r["labels"]["pbe"]["energy"]) / r["nsites"]
            for r in paired]),
        "large_force_flag_threshold_eV_per_A": 20, "large_force_flagged_pairs": len(flagged),
        "systems_with_fewer_than_three_parents": [r["chemical_system"] for r in by_system if r["parents"] < 3],
        "systems_with_parent_exceeding_70_percent": [r["chemical_system"] for r in by_system
                                                    if r["largest_parent_fraction"] > .7],
        "splits_created": False, "normalization_fitted": False}
    write_json(reports / "audit_summary.json", summary)
    lines = ["# MatPES 2025.2 binary-oxide audit", "",
        f"Validated **{len(paired):,} paired structures** across **{summary['independent_parent_groups']} parent materials**.",
        f"Proposal count reproduced: **{summary['reproduces_proposal_count']}**. Excluded matched pairs: {len(excluded)}.", "",
        "| System | PBE | r2SCAN | Valid pairs | Parents | Formulas | Atoms | Largest parent |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |"]
    for r in by_system:
        lines.append(f"| {r['chemical_system']} | {r['pbe_records']} | {r['r2scan_records']} | {r['valid_pairs']} | {r['parents']} | {r['formulas']} | {r['min_atoms']}–{r['max_atoms']} | {r['largest_parent']} |")
    lines += ["", "## Checks and interpretation", "",
        "Sources are pinned by commit, byte count and SHA-256 in `scripts/data_preparation/configs/sources.lock.json`.",
        "Pairs require equal normalized source IDs and structure hashes; ordered species, cell, Cartesian positions and periodicity are checked independently.",
        "Both fidelity labels must contain finite total energies and N×3 forces, with matching full provenance.",
        f"All {original_verified:,} selected PBE records additionally match original MatPES provenance, geometry, forces and energies within the documented rounding tolerance.",
        f"Unmatched selected records: PBE={len(unmatched['pbe'])}, r2SCAN={len(unmatched['r2scan'])}. These are inventoried, not silently added to the paired benchmark.",
        "Duplicate/conflicting-record counts refer to the selected chemical subset, not the complete source datasets.",
        f"Large-force diagnostic: {len(flagged)} pairs exceed 20 eV/Å in at least one fidelity. This is a review flag; no force-magnitude exclusions were applied.",
        "The source schema specifies total energy in eV, force in eV/Å and Cartesian coordinates in Å: https://colabfit.org/docs/configuration_schema.", "",
        "## Split readiness", "",
        "Group by explicit `parent_id` (`provenance.original_mp_id`), keeping every configuration and both fidelities together.",
        "Parent identity is verified provenance; distinct parent IDs are not proof of structural independence. Audit similar polymorphs and near-duplicate geometries when freezing the evaluation protocol.",
        "Parent counts and largest-group sizes above establish basic feasibility; actual 70/15/15 coverage and proportions still require constructing and validating a grouped split.",
        "Hf–O is particularly imbalanced: one parent contains 43 of 53 structures (81%). Exact per-system 70/15/15 proportions are therefore impossible without splitting that parent. Preserve parent integrity and report the achieved proportions.",
        "No splits or initial seeds have been created, no normalization has been fitted, and no labels have been exposed through a learner API.", "",
        "## Outputs", "",
        "`data/altan_dataset_original/structures.jsonl` contains geometry and provenance without labels.",
        "`data/altan_dataset_original/paired_oracle.jsonl` contains both fidelities and is the offline label store. Do not pass it directly to an active-learning learner.",
        "`reports/` contains per-system and per-parent inventories, unmatched records, exclusions, large-force flags and numeric summaries.",
        "Full-label descriptive summaries are curation diagnostics, not model-selection results. Freeze split rules before comparing model performance.", ""]
    (reports / "data_audit.md").write_text("\n".join(lines))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
