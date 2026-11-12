"""Public v1 data contracts. TypedDicts describe ordinary dictionaries, not copies."""

from collections.abc import Sequence
from typing import Literal, NotRequired, Protocol, TypedDict

import numpy as np
from numpy.typing import ArrayLike, NDArray

Fidelity = Literal["pbe", "r2scan"]
Query = tuple[str, Fidelity]


class Geometry(TypedDict):
    structure_id: str
    nsites: int
    atomic_numbers: ArrayLike  # [N], atomic numbers
    positions: ArrayLike  # [N, 3], angstrom
    cell: ArrayLike  # [3, 3], angstrom
    pbc: ArrayLike  # [3]


class TrainingRecord(Geometry):
    fidelity: Fidelity
    energy: NotRequired[float | None]  # TOTAL eV
    forces: NotRequired[ArrayLike | None]  # [N, 3], eV/angstrom


class Prediction(TypedDict):
    structure_ids: list[str]
    fidelities: Sequence[Fidelity]
    atom_ptr: NDArray  # [B+1]; atoms are concatenated in input order
    energy_members: NDArray  # [M, B, F], total eV
    energy_per_atom_members: NDArray  # [M, B, F], eV/atom
    energy_mean: NDArray  # [B, F], total eV
    energy_std: NDArray  # [B, F], total eV, ddof=1
    energy_covariance: NDArray  # [B, F, F], eV^2
    energy_per_atom_covariance: NDArray  # [B, F, F], (eV/atom)^2
    forces_members: NotRequired[NDArray]  # [M, A, F, 3], eV/angstrom
    forces_mean: NotRequired[NDArray]  # [A, F, 3]
    forces_std: NotRequired[NDArray]  # [A, F, 3], ddof=1


class Predictor(Protocol):
    def predict(
        self, geometries: Sequence[Geometry], batch_size: int = 8, compute_forces: bool = True
    ) -> Prediction: ...


class LabelProvider(Protocol):
    """The AL loop owns queries; predictors/acquisition only receive geometries."""

    def geometries(self) -> list[Geometry]: ...
    def eligible_queries(self) -> list[Query]: ...
    def training_records(self) -> list[TrainingRecord]: ...
    def query_batch(self, queries: Sequence[Query]) -> list[TrainingRecord]: ...
    def state_dict(self) -> dict: ...
    def restore_state(self, state: dict) -> None: ...


def validate_geometry(row: Geometry) -> None:
    """Check shape/finite-value contracts without mutating the record (temporary arrays may be allocated)."""
    if not isinstance(row.get("structure_id"), str) or not row["structure_id"]:
        raise ValueError("Geometry needs a nonempty structure_id")
    n = row["nsites"]
    if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 1:
        raise ValueError("nsites must be a positive integer")
    if np.asarray(row["atomic_numbers"]).shape != (n,):
        raise ValueError("atomic_numbers must have shape [nsites]")
    if np.asarray(row["positions"]).shape != (n, 3):
        raise ValueError("positions must have shape [nsites, 3]")
    if np.asarray(row["cell"]).shape != (3, 3) or np.asarray(row["pbc"]).shape != (3,):
        raise ValueError("Invalid cell or pbc shape")
    if not np.isfinite(row["positions"]).all() or not np.isfinite(row["cell"]).all():
        raise ValueError("Nonfinite geometry")
