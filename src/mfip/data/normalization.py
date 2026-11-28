"""Elemental energy references and NequIP output scales from revealed labels."""

import json
from importlib.resources import files

import numpy as np
from ase.data import chemical_symbols

from .records import FIDELITIES, collate_records


def fit_normalization(
    records, config, *, shift_method="isolated_atom", reference_source="matpes",
    fit_weighting="per_atom", shifts=None, scale_method="per_type_forces_rms",
):
    """Return fixed per-fidelity, per-type energy shifts and output scales.

    Shift methods: isolated_atom (bundled MatPES references), composition_fit
    (least squares), per_atom_mean (one mean for all types), or provided
    (``shifts={fidelity: {element_symbol: energy_in_eV}}``).
    Composition fits support per_atom and total_energy residual weighting.
    Scales default to Cartesian force-component RMS per element and fidelity.
    Use scale_method="forces_rms" for one shared scale per fidelity.
    Only supplied training labels enter statistics; reference files need no network.
    Entirely inactive heads get unit scales (and zero data-fitted shifts), with
    active=False in counts. Active heads require force labels and, for fitted
    shifts, energy labels. Missing elemental references raise an error.
    """
    if shift_method not in {"isolated_atom", "composition_fit", "per_atom_mean", "provided"}:
        raise ValueError(f"Unknown shift_method: {shift_method}")
    if fit_weighting not in {"per_atom", "total_energy"}:
        raise ValueError(f"Unknown fit_weighting: {fit_weighting}")
    if scale_method not in {"forces_rms", "per_type_forces_rms"}:
        raise ValueError(f"Unknown scale_method: {scale_method}")
    if shifts is not None and shift_method != "provided":
        raise ValueError("Use shift_method='provided' when supplying shifts.")
    records = list(records)
    batch = collate_records(records)
    species = {z: i for i, z in enumerate(config.species)}
    symbols = [chemical_symbols[z] for z in config.species]
    composition = np.zeros((len(records), len(species)))
    for i, row in enumerate(records):
        for z in row["atomic_numbers"]:
            if z not in species:
                raise ValueError(f"Unsupported atomic number: {z}")
            composition[i, species[z]] += 1
    sizes = composition.sum(axis=1)
    offsets = np.zeros((len(FIDELITIES), len(species)))
    scales = np.ones_like(offsets)
    counts, statistics = [], {}
    reference = None
    supplied = shifts
    if shift_method == "isolated_atom":
        if reference_source != "matpes":
            raise ValueError("Supported reference_source: 'matpes'. Use 'provided' for other references.")
        directory = files("mfip").joinpath("resources", "matpes")
        provenance = json.loads(directory.joinpath("provenance.json").read_text())
        reference = {"source": reference_source, "revision": provenance["revision"],
                     "files": provenance["files"]}
        supplied = {}
        for fidelity, name in zip(FIDELITIES, ("PBE", "R2SCAN"), strict=True):
            entries = json.loads(directory.joinpath(f"MatPES-{name}-atoms.json").read_text())
            supplied[fidelity] = {}
            for entry in entries:
                symbol = entry["elements"][0]
                if entry["nsites"] != 1 or symbol in supplied[fidelity]:
                    raise ValueError("Invalid isolated-atom reference data")
                supplied[fidelity][symbol] = float(entry["energy"])
    if shift_method in {"isolated_atom", "provided"}:
        if not isinstance(supplied, dict):
            raise ValueError("Provide shifts as {fidelity: {element_symbol: energy_in_eV}}.")
        for f, fidelity in enumerate(FIDELITIES):
            values = supplied.get(fidelity)
            if not isinstance(values, dict):
                raise ValueError(f"Missing elemental shifts for {fidelity}")
            missing = [symbol for symbol in symbols if symbol not in values]
            if missing:
                raise ValueError(f"Missing {fidelity} shifts for: {', '.join(missing)}")
            offsets[f] = [float(values[symbol]) for symbol in symbols]
        if not np.isfinite(offsets).all():
            raise ValueError("Energy shifts must be finite")

    for f, fidelity in enumerate(FIDELITIES):
        em = (batch["fidelity"] == f) & batch["energy_mask"]
        fm = (batch["fidelity"][batch["atom_batch"]] == f) & batch["force_mask"]
        active = bool(em.any() or fm.any())
        count = {"active": active, "energy_records": int(em.sum()), "force_atoms": int(fm.sum())}
        if shift_method in {"composition_fit", "per_atom_mean"} and active:
            if not em.any():
                raise ValueError(f"{shift_method} needs revealed {fidelity} energy labels")
            a = composition[em]
            y = batch["energy"][em]
            if shift_method == "per_atom_mean":
                offsets[f] = np.mean(y / sizes[em])
            else:
                missing = [symbol for symbol, present in zip(symbols, a.sum(axis=0) > 0, strict=True)
                           if not present]
                if missing:
                    raise ValueError(f"Cannot fit {fidelity} shifts without energy data for: {', '.join(missing)}")
                if fit_weighting == "per_atom":
                    a = a / sizes[em, None]
                    y = y / sizes[em]
                # Retain the previous small ridge: minimizes ||A b - y||² + 1e-8 ||b||².
                offsets[f] = np.linalg.lstsq(
                    np.vstack((a, 1e-4 * np.eye(len(species)))),
                    np.r_[y, np.zeros(len(species))], rcond=None,
                )[0]
                count["composition_rank"] = int(np.linalg.matrix_rank(a))
        if active:
            if not fm.any():
                raise ValueError(f"{scale_method} needs revealed {fidelity} force labels")
            force = batch["forces"][fm]
            rms = float(np.sqrt(np.mean(force ** 2)))
            statistics[fidelity] = {"forces_rms": rms}
            if scale_method == "forces_rms":
                scales[f] = rms
            else:
                atom_species = batch["atomic_numbers"][fm]
                per_type = {}
                for j, z in enumerate(config.species):
                    mask = atom_species == z
                    if not mask.any():
                        raise ValueError(f"Missing {fidelity} force labels for {symbols[j]}")
                    scales[f, j] = float(np.sqrt(np.mean(force[mask] ** 2)))
                    per_type[symbols[j]] = scales[f, j]
                statistics[fidelity]["per_type_forces_rms"] = per_type
            if not np.isfinite(scales[f]).all() or np.any(scales[f] <= 0):
                raise ValueError(f"{fidelity} force RMS must be finite and positive; no artificial floor is applied")
        counts.append(count)
    return {
        "per_type_energy_shifts": offsets.tolist(),
        "per_type_energy_scales": scales.tolist(),
        "species": list(config.species), "fidelities": list(FIDELITIES),
        "shift_method": shift_method, "reference": reference,
        "fit_weighting": fit_weighting if shift_method == "composition_fit" else None,
        "scale_method": scale_method, "statistics": statistics, "counts": counts,
    }
