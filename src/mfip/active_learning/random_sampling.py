"""Uniform random queries, independent of predictions, embeddings, and cost."""

import numpy as np

from ..contracts import Query
from ..data.records import FIDELITIES


def select_random(eligible_queries, k, *, fidelity="random", seed=None) -> list[Query]:
    """Sample up to k distinct structures without replacement.

    With fidelity='random', sample structures uniformly, then choose uniformly
    among each selected structure's eligible fidelities. A structure with two
    eligible fidelities has the same selection probability as one with only one.
    'pbe' or 'r2scan' filters eligibility before sampling structures.

    Returns (structure_id, fidelity) tuples accepted by oracle.query_batch.
    Repeated input pairs are deduplicated; input order does not affect seeded
    results. Exhaustion returns all eligible structures (one query each).
    Uses a local RNG; no scores, labels, predictions, costs, or LCMD are used.
    The caller records costs after selection and changes the seed across rounds.
    """
    if type(k) is not int or k < 0:
        raise ValueError("k must be a nonnegative integer")
    if fidelity not in ("random", *FIDELITIES):
        raise ValueError("fidelity must be 'random', 'pbe', or 'r2scan'")
    if seed is not None and (type(seed) is not int or seed < 0):
        raise ValueError("seed must be a nonnegative integer or None")
    levels_by_id = {}
    for query in eligible_queries:
        if not isinstance(query, (tuple, list)) or len(query) != 2:
            raise ValueError("Expected (structure_id, fidelity) pairs")
        sid, level = query
        if not isinstance(sid, str) or not sid or level not in FIDELITIES:
            raise ValueError("Invalid eligible query")
        if fidelity == "random" or level == fidelity:
            levels_by_id.setdefault(sid, set()).add(level)
    ids = sorted(levels_by_id)
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(ids), size=min(k, len(ids)), replace=False)
    result = []
    for index in chosen:
        sid = ids[int(index)]
        levels = sorted(levels_by_id[sid])
        result.append((sid, levels[int(rng.integers(len(levels)))]))
    return result
