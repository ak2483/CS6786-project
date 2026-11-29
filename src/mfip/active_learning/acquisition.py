"""Raw variance helpers and cost-weighted ranking of labeling actions.

Optional cost weighting does not turn variance into information gain. No label
queries, oracle access, calibration or retraining take place here.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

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
    utility: float | None = None
    cost: float | None = None

    @property
    def query(self) -> Query:
        """Tuple accepted by the benchmark oracle's query_batch method."""
        return self.structure_id, self.fidelity


def score_uncertainty(
    ensemble: Predictor,
    geometries: Sequence[Geometry],
    eligible_queries: Sequence[Query],
    *, fidelity: Fidelity | None = "r2scan", quantity="energy", batch_size=8,
    cost_model=None
) -> list[AcquisitionScore]:
    """Score eligible structures without revealing labels.

    fidelity=None scores all eligible structure-fidelity pairs jointly.
    cost_model optionally divides utility by query cost. Raw variances across
    fidelities are only a baseline, not estimated HF risk reductions.

    'energy': sample variance (ddof=1) of energy PER ATOM, in (eV/atom)^2.
    'forces': average sample variance across all atoms and Cartesian components
    of each structure, in (eV/angstrom)^2. Do not pool these different units.

    All eligible IDs at the selected fidelity must appear in geometries.
    Already observed pairs and other fidelities are not scored. Predictions are
    chunked to avoid retaining full-pool force/member arrays. Correction for
    within-batch diversity is absent from this baseline.
    """
    if fidelity is None:
        geometries, eligible_queries = list(geometries), list(eligible_queries)
        return [item for level in FIDELITIES
                for item in score_uncertainty(
                    ensemble, geometries, eligible_queries, fidelity=level,
                    quantity=quantity, batch_size=batch_size, cost_model=cost_model)]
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
    return (apply_costs(scored, geometries, cost_model)
            if cost_model is not None else scored)


def apply_costs(scores, geometries, cost_model):
    """Convert raw utilities to utility/cost for any eligible fidelity pairs.

    Use the same frozen CostModel as the oracle. Reweighting already weighted
    scores is rejected. This function never changes eligibility or queries labels.
    """
    scores = list(scores)
    select_top_k(scores, len(scores))  # Validate IDs, utilities and duplicates.
    rows = {}
    for row in geometries:
        sid = row["structure_id"]
        if sid in rows:
            raise ValueError("Duplicate geometry structure ID")
        rows[sid] = row
    result = []
    for item in scores:
        if item.cost is not None or item.utility is not None:
            raise ValueError("Expected raw utility scores; costs already applied")
        if item.structure_id not in rows:
            raise ValueError("Missing geometry for acquisition score")
        cost = cost_model(rows[item.structure_id], item.fidelity)
        if not math.isfinite(cost) or cost <= 0:
            raise ValueError("Query cost must be finite and positive")
        value = item.score / cost
        if not math.isfinite(value):
            raise ValueError("Nonfinite cost-weighted acquisition score")
        result.append(replace(item, score=value, utility=item.score, cost=cost))
    return result


def select_top_k(scores, k, *, budget=None, unique_structures=False):
    """Return up to k highest scores; ties break by structure ID then fidelity.

    With unique_structures=True, select at most one fidelity per structure.
    Scores must have comparable units. This independent ranking does not correct
    for redundancy within a batch. An exhausted candidate pool returns [].
    Duplicate actions and nonfinite/negative scores are rejected.
    With budget, greedily skip actions that do not fit the remaining batch
    budget. This is score-ordered selection, not an optimal knapsack solver;
    all scores must carry costs from apply_costs or score_uncertainty.
    """
    if type(k) is not int or k < 0:
        raise ValueError("k must be a nonnegative integer")
    if budget is not None and (not math.isfinite(budget) or budget < 0):
        raise ValueError("budget must be finite and nonnegative")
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
        if item.cost is not None and (not math.isfinite(item.cost) or item.cost <= 0):
            raise ValueError("Invalid query cost")
        if budget is not None and item.cost is None:
            raise ValueError("Budget selection requires query costs")
        seen.add(item.query)
    ordered = sorted(scores, key=lambda item: (-item.score, item.structure_id, item.fidelity))
    if budget is None and not unique_structures:
        return ordered[:k]
    selected, spent = [], 0.0
    selected_ids = set()
    for item in ordered:
        if len(selected) == k:
            break
        if unique_structures and item.structure_id in selected_ids:
            continue
        if budget is None or spent + item.cost <= budget:
            selected.append(item)
            selected_ids.add(item.structure_id)
            if budget is not None:
                spent += item.cost
    return selected
