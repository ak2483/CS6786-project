"""Rebuild fixed-geometry PBE/r2SCAN pw.x timing inputs from the frozen pool."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
DATA = REPO / "data" / "altan_dataset_screened"
PSEUDOS = json.loads((ROOT / "pseudopotentials.json").read_text(encoding="utf-8"))
ELEMENTS = {8: ("O", 15.999), 12: ("Mg", 24.305), 13: ("Al", 26.9815385),
            14: ("Si", 28.085), 22: ("Ti", 47.867), 30: ("Zn", 65.38),
            40: ("Zr", 91.224), 72: ("Hf", 178.49)}
KSPACING_INV_A = 0.22
ECUTWFC_RY = 50
ECUTRHO_RY = 400

# The last two cases extend the size range; cases 04 and 07 share SiO2 chemistry.
TARGETS = [
    ("01_mgo_2", "Mg-O", "MgO", 2),
    ("02_zno_2", "Zn-O", "OZn", 2),
    ("03_hfo2_3", "Hf-O", "HfO2", 3),
    ("04_sio2_6", "Si-O", "O2Si", 6),
    ("05_al2o3_10", "Al-O", "Al2O3", 10),
    ("06_tio2_12", "Ti-O", "O2Ti", 12),
    ("07_sio2_18", "Si-O", "O2Si", 18),
    ("08_zro2_36", "Zr-O", "O2Zr", 36),
]


def volume_per_atom(record: dict) -> float:
    return abs(float(np.linalg.det(np.asarray(record["cell"])))) / record["nsites"]


def choose_cases() -> list[tuple[str, dict]]:
    pool = set(json.loads((DATA / "split_manifest.json").read_text(encoding="utf-8"))
               ["splits"]["acquisition_pool"])
    quality = {
        row["structure_id"]: float(row["min_distance_ratio"])
        for row in csv.DictReader((DATA / "structure_quality.csv").open(encoding="utf-8", newline=""))
    }
    records = [json.loads(line) for line in (DATA / "structures.jsonl").open(encoding="utf-8")]
    chosen = []
    for name, system, formula, nsites in TARGETS:
        candidates = [record for record in records
                      if record["structure_id"] in pool
                      and record["chemical_system"] == system
                      and record["formula"] == formula
                      and record["nsites"] == nsites
                      and quality[record["structure_id"]] >= 0.8]
        if not candidates:
            raise ValueError(f"No screened pool candidates for {name}")
        median = float(np.median([volume_per_atom(record) for record in candidates]))
        record = min(candidates, key=lambda item: (
            abs(volume_per_atom(item) - median), item["structure_id"]))
        chosen.append((name, record))
    return chosen


def kmesh(cell: np.ndarray) -> tuple[int, int, int]:
    reciprocal = 2 * np.pi * np.linalg.inv(cell).T
    mesh = np.maximum(1, np.ceil(np.linalg.norm(reciprocal, axis=1) / KSPACING_INV_A))
    return tuple(int(value) for value in mesh)


def make_input(name: str, record: dict, fidelity: str, mesh: tuple[int, int, int]) -> str:
    cell = np.asarray(record["cell"], dtype=float)
    positions = np.asarray(record["positions"], dtype=float)
    numbers = record["atomic_numbers"]
    fractional = (positions @ np.linalg.inv(cell)) % 1.0
    species = sorted(set(numbers))
    if len(numbers) != record["nsites"] or len(positions) != len(numbers):
        raise ValueError(f"Invalid atom count for {name}")
    if not all(record["pbc"]):
        raise ValueError(f"Nonperiodic structure: {name}")
    if not set(species).issubset(ELEMENTS):
        raise ValueError(f"Missing element mapping for {name}")
    output = [
        f"! {name} | {record['source_id']} | {record['structure_id']}",
        "! Static energy/force timing only; run from qe_timing/.",
        "&CONTROL",
        "  calculation = 'scf',",
        f"  prefix = '{name}_{fidelity}',",
        f"  outdir = './scratch/{name}_{fidelity}/',",
        "  pseudo_dir = './pseudo/',",
        "  tprnfor = .true.,",
        "  tstress = .false.,",
        "  disk_io = 'low',",
        "/",
        "&SYSTEM",
        "  ibrav = 0,",
        f"  nat = {len(numbers)},",
        f"  ntyp = {len(species)},",
        f"  input_dft = '{'PBE' if fidelity == 'pbe' else 'R2SCAN'}',",
        f"  ecutwfc = {ECUTWFC_RY},",
        f"  ecutrho = {ECUTRHO_RY},",
        "  nspin = 1,",
        "  occupations = 'smearing',",
        "  smearing = 'mv',",
        "  degauss = 0.01,",
        "/",
        "&ELECTRONS",
        "  conv_thr = 1.0d-8,",
        "  electron_maxstep = 200,",
        "  mixing_beta = 0.3,",
        "/",
        "ATOMIC_SPECIES",
    ]
    for number in species:
        symbol, mass = ELEMENTS[number]
        if symbol not in PSEUDOS["files"]:
            raise ValueError(f"Missing pseudopotential for {symbol}")
        output.append(f"{symbol} {mass:.8f} {symbol}.upf")
    output.append("ATOMIC_POSITIONS crystal")
    for number, position in zip(numbers, fractional, strict=True):
        symbol = ELEMENTS[number][0]
        output.append(f"{symbol} {position[0]:.15f} {position[1]:.15f} {position[2]:.15f}")
    output.append("K_POINTS automatic")
    output.append(f"{mesh[0]} {mesh[1]} {mesh[2]} 0 0 0")
    output.append("CELL_PARAMETERS angstrom")
    output.extend(" ".join(f"{value:.15f}" for value in vector) for vector in cell)
    return "\n".join(output) + "\n"


def main() -> None:
    results = []
    for name, record in choose_cases():
        cell = np.asarray(record["cell"], dtype=float)
        mesh = kmesh(cell)
        target = ROOT / "inputs" / name
        target.mkdir(parents=True, exist_ok=True)
        for fidelity in ("pbe", "r2scan"):
            (target / f"{fidelity}.in").write_text(
                make_input(name, record, fidelity, mesh), encoding="ascii", newline="\n")
        results.append({
            "case": name,
            "structure_id": record["structure_id"],
            "source_id": record["source_id"],
            "parent_id": record["parent_id"],
            "split": "acquisition_pool",
            "chemical_system": record["chemical_system"],
            "formula_as_stored": record["formula"],
            "nat": record["nsites"],
            "volume_A3_per_atom": round(volume_per_atom(record), 6),
            "kmesh": mesh,
            "full_mesh_kpoints": math.prod(mesh),
        })
    manifest = {
        "source_dataset": "data/altan_dataset_screened",
        "selection": "Geometry-only median volume per atom within each fixed system/formula/size stratum; min periodic distance/radius ratio >= 0.8",
        "kspacing_inv_A": KSPACING_INV_A,
        "ecutwfc_Ry": ECUTWFC_RY,
        "ecutrho_Ry": ECUTRHO_RY,
        "cases": results,
    }
    (ROOT / "cases.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for item in results:
        print(f"{item['case']}: {item['source_id']} | kmesh {item['kmesh']}")


if __name__ == "__main__":
    main()
