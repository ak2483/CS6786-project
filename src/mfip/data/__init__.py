"""Generic data adapters; actual datasets live outside this package."""

from .normalization import fit_normalization
from .records import FIDELITIES, collate_records

__all__ = ["FIDELITIES", "collate_records", "combine_batches", "prepare_batch", "fit_normalization"]


def __getattr__(name):
    if name in ("combine_batches", "prepare_batch"):
        from . import graph
        value = getattr(graph, name)
        globals()[name] = value
        return value
    raise AttributeError(name)

from .config import NormalizationConfig
__all__ += ["NormalizationConfig"]
