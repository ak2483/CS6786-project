"""Selection choices and the number of active-learning acquisition rounds."""
from dataclasses import dataclass

from ..data.records import FIDELITIES


@dataclass(frozen=True)
class SelectionConfig:
    method: str = "cross_fidelity_variance_reduction"
    target_quantity: str = "forces"
    hf_fidelity: str = "r2scan"
    k: int = 50
    batch_method: str = "weighted_lcmd"
    weight_clusters: bool = True
    weight_points: bool = True
    random_fidelity: str = "random"
    seed: int = 6786
    lcmd_center_mode: str = "batch_only"

    def __post_init__(self):
        if self.method not in {"random", "predictive_variance", "cross_fidelity_variance_reduction"}:
            raise ValueError("Unknown selection method")
        if self.target_quantity not in {"energy", "forces"}:
            raise ValueError("target_quantity must be 'energy' or 'forces'")
        if self.hf_fidelity not in FIDELITIES:
            raise ValueError("Unknown target fidelity")
        if type(self.k) is not int or self.k < 0:
            raise ValueError("k must be a nonnegative integer")
        if self.batch_method not in {"independent", "weighted_lcmd"}:
            raise ValueError("Unknown batch_method")
        if self.lcmd_center_mode not in {"batch_only", "training_and_batch"}:
            raise ValueError("lcmd_center_mode must be batch_only or training_and_batch")
        if self.method == "random" and self.batch_method != "independent":
            raise ValueError("Random sampling requires batch_method='independent'; Random x LCMD is not supported")
        if any(type(v) is not bool for v in (self.weight_clusters, self.weight_points)):
            raise ValueError("LCMD weights must be bool")
        if self.random_fidelity not in ("random", *FIDELITIES):
            raise ValueError("random_fidelity must be 'random', 'pbe', or 'r2scan'")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")


@dataclass(frozen=True)
class ActiveLearningConfig:
    """Number of acquisitions; N rounds require N + 1 fresh ensemble fits."""

    rounds: int = 10

    def __post_init__(self):
        if type(self.rounds) is not int or self.rounds < 0:
            raise ValueError("rounds must be a nonnegative integer")
