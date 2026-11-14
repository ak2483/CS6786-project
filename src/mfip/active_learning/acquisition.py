"""Fixed-fidelity maximum-variance acquisition from ensemble disagreement.

This is not a GP posterior or cost-aware information-gain policy. No label
queries, oracle access, calibration or retraining take place here.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..contracts import Fidelity, Geometry, Predictor, Query
from ..data.records import FIDELITIES

_GEOMETRY_KEYS = ("structure_id", "nsites", "atomic_numbers", "positions", "cell", "pbc")


@dataclass(frozen=True)
class AcquisitionScore:
    """One eligible labeling action and its nonnegative uncertainty score."""

    structure_id: str
    fidelity: Fidelity
    score: float

    @property
    def query(self) -> Query:
        """Tuple accepted by the benchmark oracle's query_batch method."""
        return self.structure_id, self.fidelity


def score_uncertainty(
    ensemble: Predictor,
    geometries: Sequence[Geometry],
    eligible_queries: Sequence[Query],
    *, fidelity: Fidelity = "r2scan", quantity="energy", batch_size=8
) -> list[AcquisitionScore]:
    """Score eligible structures at ONE chosen fidelity without revealing labels.

    'energy': sample variance (ddof=1) of energy PER ATOM, in (eV/atom)^2.
    'forces': average sample variance across all atoms and Cartesian components
    of each structure, in (eV/angstrom)^2. Do not pool these different units.

    All eligible IDs at the selected fidelity must appear in geometries.
    Already observed pairs and other fidelities are not scored. Predictions are
    chunked to avoid retaining full-pool force/member arrays. Cost handling and
    within-batch diversity are deliberately absent from this baseline.
    """
    if fidelity not in FIDELITIES:
        raise ValueError(f"Unknown fidelity: {fidelity}")
    if quantity not in ("energy", "forces"):
        raise ValueError("quantity must be 'energy' or 'forces'")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    rows = {}
    for row in geometries:
        sid = row["structure_id"]
        if not isinstance(sid, str) or not sid or sid in rows:
            raise ValueError("Geometry structure IDs must be unique nonempty strings")
        rows[sid] = row
    eligible = set()
    for sid, level in eligible_queries:
        if not isinstance(sid, str) or not sid or level not in FIDELITIES:
            raise ValueError("Invalid eligible query")
        if level == fidelity:
            eligible.add(sid)
    if eligible - rows.keys():
        raise ValueError("Some eligible structures are missing from geometries")
    ordered = sorted(eligible)
    scored = []
    for start in range(0, len(ordered), batch_size):
        ids = ordered[start : start + batch_size]
        # Explicitly drop labels even if labeled records were supplied.
        batch = [{key: rows[sid][key] for key in _GEOMETRY_KEYS} for sid in ids]
        pred = ensemble.predict(batch, batch_size=batch_size, compute_forces=quantity == "forces")
        if list(pred["structure_ids"]) != ids:
            raise ValueError("Prediction structure order does not match candidates")
        levels = list(pred["fidelities"])
        if len(set(levels)) != len(levels) or fidelity not in levels:
            raise ValueError("Invalid prediction fidelity order")
        f = levels.index(fidelity)
        if quantity == "energy":
            values = np.asarray(pred["energy_per_atom_members"], dtype=float)
            if values.ndim != 3 or values.shape[1:] != (len(ids), len(levels)):
                raise ValueError("Invalid energy member array shape")
            values = values[:, :, f]
        else:
            values = np.asarray(pred["forces_members"], dtype=float)
            sizes = [row["nsites"] for row in batch]
            if any(not isinstance(n, (int, np.integer)) or n < 1 for n in sizes):
                raise ValueError("Each structure must have a positive atom count")
            ptr = np.r_[0, np.cumsum(sizes)]
            if not np.array_equal(pred["atom_ptr"], ptr):
                raise ValueError("Prediction atom boundaries do not match candidates")
            if values.ndim != 4 or values.shape[1:] != (ptr[-1], len(levels), 3):
                raise ValueError("Invalid force member array shape")
            values = values[:, :, f, :]
        if values.shape[0] < 2 or not np.isfinite(values).all():
            raise ValueError("Need at least two finite ensemble member predictions")
        variance = np.var(values, axis=0, ddof=1)
        if quantity == "forces":
            variance = np.array([variance[ptr[i] : ptr[i + 1]].mean() for i in range(len(ids))])
        if not np.isfinite(variance).all():
            raise ValueError("Nonfinite acquisition scores")
        scored.extend(
            AcquisitionScore(sid, fidelity, float(value))
            for sid, value in zip(ids, variance, strict=True)
        )
    return scored


def select_top_k(scores, k):
    """Return up to k highest scores; ties break by structure ID then fidelity.

    Scores must have comparable units. This independent ranking does not correct
    for redundancy within a batch. An exhausted candidate pool returns [].
    Duplicate actions and nonfinite/negative scores are rejected.
    """
    if type(k) is not int or k < 0:
        raise ValueError("k must be a nonnegative integer")
    scores = list(scores)
    seen = set()
    for item in scores:
        if not isinstance(item, AcquisitionScore):
            raise ValueError("Expected AcquisitionScore items")
        if (
            not isinstance(item.structure_id, str)
            or not item.structure_id
            or item.fidelity not in FIDELITIES
            or not math.isfinite(item.score)
            or item.score < 0
            or item.query in seen
        ):
            raise ValueError("Invalid or duplicate acquisition score")
        seen.add(item.query)
    return sorted(scores, key=lambda item: (-item.score, item.structure_id, item.fidelity))[:k]
