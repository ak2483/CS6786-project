"""Predictive variance of energy per atom or force components, per query cost.

PV measures disagreement at the queried fidelity, not transfer to HF.
"""
import numpy as np

from .acquisition import AcquisitionScore, apply_costs, _GEOMETRY_KEYS
from ..data.records import FIDELITIES


def _variance_key(target_quantity):
    if target_quantity not in ("energy", "forces"):
        raise ValueError("target_quantity must be 'energy' or 'forces'")
    return "energy_variance" if target_quantity == "energy" else "force_variance"


def _component_moments(values):
    """Sample variances and reductions, axes (..., queried head, target head).

    Values have axes (member, ..., head). Center after subtracting one member
    so identical nonzero predictions have exactly zero variance. No noise,
    variance floor or fitted correlation threshold is introduced.
    """
    centered = values - values[:1]
    centered -= centered.mean(axis=0)
    # Normalize before squaring to avoid overflow/underflow in correlations.
    amplitude = np.max(np.abs(centered), axis=0)
    unit = np.divide(centered, amplitude, out=np.zeros_like(centered), where=amplitude > 0)
    norm = np.sqrt(np.sum(unit**2, axis=0))
    unit = np.divide(unit, norm, out=np.zeros_like(unit), where=norm > 0)
    variance = np.sum(centered**2, axis=0) / (values.shape[0] - 1)
    correlation = np.einsum('m...q,m...t->...qt', unit, unit)
    if (not np.isfinite(variance).all() or not np.isfinite(correlation).all()
            or np.any(np.abs(correlation) > 1 + 1e-12)):
        raise ValueError("Invalid cross-fidelity moments")
    # Only correct floating-point Cauchy-Schwarz roundoff, not estimated noise.
    correlation = np.clip(correlation, -1.0, 1.0)
    reduction = correlation**2 * variance[..., None, :]
    for j in range(values.shape[-1]):
        reduction[..., j, j] = variance[..., j]
    return variance, reduction


def predict_variances(ensemble, geometries, *, batch_size=8):
    """Predict both fidelities once per batch; retain variance and marginal reduction summaries.

    Forces are reduced per structure and discarded after each batch. Small energy
    member arrays are retained for notebook diagnostics. Variances use ddof=1.
    Reduction arrays have axes (structure, queried fidelity, target fidelity).
    Each LF component explains covariance**2 / LF variance of its matching HF
    component; force reductions are averaged AFTER this calculation. Zero query
    variance gives zero reduction, and diagonal entries are the target variance.
    These are local linear proxies, not full-vector conditional covariances.
    Empty geometries return an empty summary without calling the predictor.
    """
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    geometries = list(geometries)
    ids = [r["structure_id"] for r in geometries]
    if len(ids) != len(set(ids)) or any(not isinstance(s, str) or not s for s in ids):
        raise ValueError("Geometry IDs must be unique nonempty strings")
    energies, force_variances, levels, members = [], [], None, None
    energy_variances, energy_reductions, force_reductions = [], [], []
    for start in range(0, len(ids), batch_size):
        batch = [{k:r[k] for k in _GEOMETRY_KEYS} for r in geometries[start:start+batch_size]]
        sizes = [r["nsites"] for r in batch]
        if any(not isinstance(n,(int,np.integer)) or n < 1 for n in sizes):
            raise ValueError("Invalid atom count")
        ptr = np.r_[0, np.cumsum(sizes)]
        pred = ensemble.predict(batch, batch_size=batch_size, compute_forces=True)
        current_levels = list(pred["fidelities"])
        if list(pred["structure_ids"]) != ids[start:start+batch_size]:
            raise ValueError("Prediction structure order mismatch")
        if len(current_levels)!=len(set(current_levels)) or set(current_levels)!=set(FIDELITIES):
            raise ValueError("Expected both prediction fidelities")
        if levels is not None and levels != current_levels:
            raise ValueError("Prediction fidelity order changed between batches")
        levels = current_levels
        e = np.asarray(pred["energy_per_atom_members"], dtype=float)
        f = np.asarray(pred["forces_members"], dtype=float)
        if e.ndim != 3 or e.shape[1:] != (len(batch),len(levels)) or e.shape[0]<2:
            raise ValueError("Invalid energy member predictions")
        if f.shape != (e.shape[0],ptr[-1],len(levels),3) or not np.array_equal(pred["atom_ptr"],ptr):
            raise ValueError("Invalid force predictions or atom boundaries")
        if not np.isfinite(e).all() or not np.isfinite(f).all():
            raise ValueError("Nonfinite ensemble predictions")
        if members is not None and members != e.shape[0]:
            raise ValueError("Ensemble member count changed")
        members = e.shape[0]
        ve, re = _component_moments(e)
        vf, rf = _component_moments(np.moveaxis(f, 2, -1))
        energy_variances.extend(ve)
        energy_reductions.extend(re)
        force_variances.extend(vf[ptr[i]:ptr[i+1]].mean(axis=(0,1)) for i in range(len(batch)))
        force_reductions.extend(rf[ptr[i]:ptr[i+1]].mean(axis=(0,1)) for i in range(len(batch)))
        energies.append(e)
    e = np.concatenate(energies,axis=1) if energies else np.empty((0,0,len(FIDELITIES)))
    return {"structure_ids": np.asarray(ids,dtype=str),
            "fidelities": np.asarray(levels or FIDELITIES,dtype=str),
            "energy_per_atom_members": e,
            "energy_variance": np.asarray(energy_variances).reshape(len(ids),len(FIDELITIES)),
            "force_variance": np.asarray(force_variances).reshape(len(ids),len(FIDELITIES)),
            "energy_variance_reduction": np.asarray(energy_reductions).reshape(len(ids),len(FIDELITIES),len(FIDELITIES)),
            "force_variance_reduction": np.asarray(force_reductions).reshape(len(ids),len(FIDELITIES),len(FIDELITIES))}


def score_predictive_variance(predictions, geometries, eligible_queries, *,
                              target_quantity, cost_model):
    """Score one physical quantity: sample variance divided by query cost.

    Energy utility is in (eV/atom)^2. Force utility is the mean component
    variance over 3N coordinates, in (eV/angstrom)^2. Only the selected quantity
    enters ranking; there are no E/F mixing weights or acquisition scales.
    Eligibility is supplied by the caller; no labels are consulted.
    """
    key = _variance_key(target_quantity)
    geometries = list(geometries)
    ids, levels = list(predictions["structure_ids"]), list(predictions["fidelities"])
    if len(ids)!=len(set(ids)) or len(levels)!=len(set(levels)) or set(levels)!=set(FIDELITIES):
        raise ValueError("Invalid variance summary IDs or fidelities")
    if ids != [r["structure_id"] for r in geometries]:
        raise ValueError("Variance summary geometry order mismatch")
    variance = np.asarray(predictions[key], dtype=float)
    if (variance.shape != (len(ids), len(levels))
            or not np.isfinite(variance).all() or (variance < 0).any()):
        raise ValueError("Invalid variance array")
    queries = list(eligible_queries)
    if len(queries)!=len(set(queries)):
        raise ValueError("Duplicate eligible queries")
    index = {sid:i for i,sid in enumerate(ids)}
    raw = []
    for sid,fidelity in sorted(queries):
        if sid not in index or fidelity not in levels:
            raise ValueError("Missing eligible geometry or fidelity")
        utility = float(variance[index[sid], levels.index(fidelity)])
        raw.append(AcquisitionScore(sid, fidelity, utility))
    return apply_costs(raw, geometries, cost_model)
