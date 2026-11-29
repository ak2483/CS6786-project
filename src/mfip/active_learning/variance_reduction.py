"""Cross-Fidelity Variance Reduction (CFVR) per labeling cost.

This local linear proxy estimates HF squared-risk reduction under a Gaussian
approximation. It does not model retraining, other structures, or cross-component
information. Force scores can depend on coordinate orientation. Small ensembles
can give overconfident correlations. No observation noise is introduced.
"""

import numpy as np

from .variance import _variance_key, score_predictive_variance
from ..data.records import FIDELITIES


def score_cross_fidelity_variance_reduction(predictions, geometries, eligible_queries, *,
                                             target_quantity, cost_model, hf_fidelity="r2scan"):
    """Score LF by cov(L,H)**2 / var(L), HF by var(H), then divide by cost.

    Use predict_variances to generate the summary. Reduction arrays have axes
    (structure, queried fidelity, target fidelity); the target is hf_fidelity.
    Force reductions must be calculated BEFORE averaging atoms/components.
    Identical LF member predictions explain zero variance; HF zero variance
    likewise gives zero utility. Perfect nonconstant correlation is finite.
    Eligibility is supplied by the caller; no oracle labels are accessed.
    """
    variance_key = _variance_key(target_quantity)
    if hf_fidelity not in FIDELITIES:
        raise ValueError("Invalid HF fidelity")
    levels = list(predictions['fidelities'])
    if len(levels) != len(set(levels)) or set(levels) != set(FIDELITIES):
        raise ValueError("Expected both distinct fidelities")
    target = levels.index(hf_fidelity)
    n = len(predictions['structure_ids'])
    summary = dict(predictions)
    key = variance_key + '_reduction'
    if key not in predictions:
        raise ValueError("Variance-only cache cannot score reduction; rerun predict_variances")
    reduction = np.asarray(predictions[key], dtype=float)
    variance = np.asarray(predictions[variance_key], dtype=float)
    if (reduction.shape != (n, len(levels), len(levels))
            or variance.shape != (n, len(levels))
            or not np.isfinite(reduction).all() or not np.isfinite(variance).all()
            or (reduction < 0).any() or (variance < 0).any()):
        raise ValueError("Invalid variance-reduction summary")
    upper = variance[:, None, :]
    if np.any((reduction > upper) & ~np.isclose(reduction, upper, rtol=1e-10, atol=0)):
        raise ValueError("Reduction cannot exceed target variance")
    if not np.allclose(np.diagonal(reduction, axis1=1, axis2=2), variance,
                       rtol=1e-10, atol=0):
        raise ValueError("Same-fidelity reduction must equal target variance")
    summary[variance_key] = reduction[:, :, target]
    return score_predictive_variance(summary, geometries, eligible_queries,
                                     target_quantity=target_quantity, cost_model=cost_model)
