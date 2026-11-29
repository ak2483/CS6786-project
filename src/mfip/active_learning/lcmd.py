"""Acquisition-weighted LCMD on shared structure embeddings.

This is a geometric batch heuristic, not joint conditional information gain.
Costs are already included in the caller's scores; no budget is imposed here.
"""

import numpy as np

from .acquisition import select_top_k


def _embedding_table(summary):
    ids = list(summary["structure_ids"])
    values = np.asarray(summary["embeddings"], dtype=float)
    if (any(not isinstance(sid, str) or not sid for sid in ids)
            or len(set(ids)) != len(ids) or values.ndim != 2
            or values.shape[0] != len(ids) or values.shape[1] == 0
            or not np.isfinite(values).all()):
        raise ValueError("Expected unique structure_ids and finite embeddings [N,D]")
    return ids, values


def select_lcmd(scores, k, *, pool_embeddings, training_embeddings=None,
                weight_clusters=True, weight_points=True, return_trace=False):
    """Select up to k DISTINCT structures, retaining each best eligible fidelity.

    Each embedding table contains structure_ids and embeddings [N,D]. By default,
    centers come only from structures selected in the current batch. The first
    query maximizes acquisition score; historical labels do not create centers.
    Passing training_embeddings explicitly initializes historical centers instead
    (the training_and_batch mode used for comparison). Such centers can suppress
    other-fidelity upgrades at the same geometry through zero distance.
    Assignments use unweighted Euclidean distance. Cluster sums
    and within-cluster priorities optionally multiply squared distance by score.
    No score is recomputed and no labels are accessed while constructing a batch.

    With no centers, start at the maximum acquisition score. If all cluster sums
    or all priorities in the chosen cluster vanish, fall back to acquisition.
    Ties use acquisition, then structure ID/fidelity; cluster ties use center ID.
    Candidate exhaustion returns fewer than k. Returned AcquisitionScore objects
    are unchanged. return_trace=True additionally returns per-step diagnostics.
    """
    if any(type(flag) is not bool for flag in (weight_clusters, weight_points, return_trace)):
        raise ValueError("Weight and trace options must be bool")
    scores = list(scores)
    ordered = select_top_k(scores, len(scores))
    if type(k) is not int or k < 0:
        raise ValueError("k must be a nonnegative integer")
    pool_ids, pool = _embedding_table(pool_embeddings)
    if training_embeddings is None:
        train_ids, train = [], np.empty((0, pool.shape[1]))
    else:
        train_ids, train = _embedding_table(training_embeddings)
    if pool.shape[1] != train.shape[1]:
        raise ValueError("Pool and training embedding dimensions differ")
    pool_index = {sid: i for i, sid in enumerate(pool_ids)}
    if any(item.structure_id not in pool_index for item in ordered):
        raise ValueError("Missing eligible structure embedding")
    for sid, value in zip(train_ids, train):
        if sid in pool_index and not np.array_equal(value, pool[pool_index[sid]]):
            raise ValueError("Same structure has inconsistent pool/training embeddings")
    best = {}
    for item in ordered:
        best.setdefault(item.structure_id, item)
    ids = sorted(best)
    items = [best[sid] for sid in ids]
    weights = np.array([item.score for item in items], dtype=float)
    features = pool[[pool_index[sid] for sid in ids]]
    n = len(ids)
    active = np.ones(n, dtype=bool)
    distance2 = np.full(n, np.inf)
    assignment = np.full(n, -1, dtype=int)
    center_ids = []

    def add_center(sid, value):
        nonlocal distance2, assignment
        delta = features - value
        squared = np.einsum("ij,ij->i", delta, delta)
        if not np.isfinite(squared).all():
            raise ValueError("Embedding distance overflow")
        closer = squared < distance2
        distance2[closer] = squared[closer]
        assignment[closer] = len(center_ids)
        center_ids.append(sid)

    for j in sorted(range(len(train_ids)), key=lambda j: train_ids[j]):
        add_center(train_ids[j], train[j])

    def pick(mask, priority):
        indices = np.flatnonzero(mask)
        # IDs are sorted, so the remaining tie is resolved by first occurrence.
        indices = indices[priority[indices] == priority[indices].max()]
        return int(indices[np.argmax(weights[indices])])

    selected, trace = [], []
    for step in range(min(k, n)):
        cluster_score = None
        fallback = ""
        if not center_ids:
            chosen = pick(active, weights)
            fallback = "no_centers"
            priority_value = None
        else:
            cluster_terms = distance2[active] * (weights[active] if weight_clusters else 1.0)
            cluster_scores = np.bincount(assignment[active], weights=cluster_terms,
                                         minlength=len(center_ids))
            if not np.isfinite(cluster_scores).all():
                raise ValueError("LCMD cluster score overflow")
            if cluster_scores.max() == 0:
                chosen = pick(active, weights)
                fallback = "zero_cluster_scores"
                cluster_score = 0.0
                priority_value = float(weights[chosen] * distance2[chosen] if weight_points else distance2[chosen])
            else:
                tied = np.flatnonzero(cluster_scores == cluster_scores.max())
                center = min(tied, key=lambda j: (center_ids[j], j))
                cluster_score = float(cluster_scores[center])
                mask = active & (assignment == center)
                priority = distance2 * (weights if weight_points else 1.0)
                if not np.isfinite(priority[active]).all():
                    raise ValueError("LCMD point priority overflow")
                if priority[mask].max() == 0:
                    chosen = pick(mask, weights)
                    fallback = "zero_point_priorities"
                else:
                    chosen = pick(mask, priority)
                priority_value = float(priority[chosen])
        item = items[chosen]
        selected.append(item)
        trace.append({"step": step + 1, "structure_id": item.structure_id,
                      "fidelity": item.fidelity,
                      "center_id": center_ids[assignment[chosen]] if center_ids else None,
                      "distance": float(np.sqrt(distance2[chosen])) if center_ids else None,
                      "cluster_score": cluster_score, "selection_priority": priority_value,
                      "fallback": fallback})
        active[chosen] = False
        add_center(item.structure_id, features[chosen])
    return (selected, trace) if return_trace else selected
