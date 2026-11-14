"""In-memory structure/label contract; no dataset or filesystem access."""

import math

import numpy as np

from ..contracts import validate_geometry

FIDELITIES = ("pbe", "r2scan")


def collate_records(records):
    """Batch raw periodic structures using NumPy; preserve all atom ordering.

    One record per structure–fidelity pair. Missing energy/force labels have
    explicit false masks and zero placeholders. These placeholders must never
    enter the loss. Energies remain total eV, coordinates Å, forces eV/Å.
    Build model-specific periodic neighbor graphs downstream.
    """
    records = list(records)
    if not records:
        raise ValueError("Cannot batch an empty list")
    for row in records:
        validate_geometry(row)
    sizes = [int(r["nsites"]) for r in records]
    ptr = np.r_[0, np.cumsum(sizes)]
    energies, energy_mask, forces, force_mask = [], [], [], []
    for row, n in zip(records, sizes, strict=True):
        if row.get("fidelity") not in FIDELITIES:
            raise ValueError("Each training record needs a valid fidelity")
        observed_e, observed_f = row.get("energy") is not None, row.get("forces") is not None
        energy = float(row["energy"]) if observed_e else 0.0
        force = np.asarray(row["forces"], dtype=float) if observed_f else np.zeros((n, 3))
        if not math.isfinite(energy) or force.shape != (n, 3) or not np.isfinite(force).all():
            raise ValueError("Invalid labels")
        energies.append(energy)
        energy_mask.append(observed_e)
        forces.append(force)
        force_mask.extend([observed_f] * n)
    return {
        "structure_ids": [r["structure_id"] for r in records],
        "atomic_numbers": np.concatenate(
            [np.asarray(r["atomic_numbers"], dtype=np.int64) for r in records]
        ),
        "positions": np.concatenate([np.asarray(r["positions"], dtype=float) for r in records]),
        "cell": np.asarray([r["cell"] for r in records], dtype=float),
        "pbc": np.asarray([r["pbc"] for r in records], dtype=bool),
        "atom_ptr": ptr.astype(np.int64),
        "atom_batch": np.repeat(np.arange(len(records)), sizes),
        "fidelity": np.asarray([FIDELITIES.index(r["fidelity"]) for r in records], dtype=np.int64),
        "energy": np.asarray(energies),
        "energy_mask": np.asarray(energy_mask, dtype=bool),
        "forces": np.concatenate(forces),
        "force_mask": np.asarray(force_mask, dtype=bool),
    }
