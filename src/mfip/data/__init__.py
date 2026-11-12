"""Generic data adapters; actual datasets live outside this package."""

from .graph import combine_batches, prepare_batch
from .normalization import fit_normalization
from .records import FIDELITIES, collate_records

__all__ = ["FIDELITIES", "collate_records", "combine_batches", "prepare_batch", "fit_normalization"]
