"""Training-only elemental references and label scales."""

import numpy as np

from .records import collate_records


def fit_normalization(records, config):
    """Least-squares elemental references and loss scales, from TRAINING only.

    Fit energy/atom against composition fractions with a tiny ridge penalty.
    Missing fidelity/species references remain zero and are reported; no
    validation statistics, pretrained values or unrevealed labels are used.
    """
    batch = collate_records(records)
    species = {z: i for i, z in enumerate(config.species)}
    composition = np.zeros((len(records), len(species)))
    for i, row in enumerate(records):
        for z in row["atomic_numbers"]:
            if z not in species:
                raise ValueError("Unsupported atomic number: %s" % z)
            composition[i, species[z]] += 1
    sizes = composition.sum(axis=1)
    composition /= sizes[:, None]
    offsets = np.zeros((2, len(species)))
    escale, fscale = np.ones(2), np.ones(2)
    counts = []
    for f in range(2):
        mask = (batch["fidelity"] == f) & batch["energy_mask"]
        a = composition[mask]
        y = batch["energy"][mask] / sizes[mask]
        if len(y):
            offsets[f] = np.linalg.lstsq(
                np.vstack((a, 1e-4 * np.eye(len(species)))),
                np.r_[y, np.zeros(len(species))],
                rcond=None,
            )[0]
            escale[f] = max(0.1, float(np.sqrt(np.mean((y - a @ offsets[f]) ** 2))))
        fm = (batch["fidelity"][batch["atom_batch"]] == f) & batch["force_mask"]
        if fm.any():
            fscale[f] = max(0.1, float(np.sqrt(np.mean(batch["forces"][fm] ** 2))))
        counts.append(
            {
                "energy_records": int(mask.sum()),
                "force_atoms": int(fm.sum()),
                "energy_species": [
                    int(z) for z, hit in zip(config.species, a.sum(axis=0) > 0, strict=True) if hit
                ],
            }
        )
    return {
        "offsets": offsets.tolist(),
        "energy_scale": escale.tolist(),
        "force_scale": fscale.tolist(),
        "counts": counts,
    }
