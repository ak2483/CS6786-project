"""NequIP model hyperparameters."""

from dataclasses import dataclass


@dataclass
class ModelConfig:
    species: tuple = (3, 8, 11, 12, 13, 14, 19, 20, 22, 30, 31, 32, 40, 49, 50, 72)
    cutoff: float = 4.0
    num_layers: int = 3
    num_features: int = 16
    l_max: int = 1
    num_basis: int = 8
    invariant_layers: int = 2
    invariant_neurons: int = 32
    avg_num_neighbors: float = 16.0
    dtype: str = "float64"

    def __post_init__(self):
        self.species = tuple(self.species)
        if not self.species or len(set(self.species)) != len(self.species):
            raise ValueError("Species must be a nonempty unique sequence")
        if self.dtype not in ("float32", "float64"):
            raise ValueError("dtype must be float32 or float64")
        if self.l_max < 0 or self.invariant_layers < 1:
            raise ValueError("l_max must be nonnegative and radial depth must be positive")
        if (
            min(
                self.cutoff,
                self.avg_num_neighbors,
                self.num_layers,
                self.num_features,
                self.num_basis,
                self.invariant_neurons,
            )
            <= 0
        ):
            raise ValueError("Model sizes and cutoff must be positive")
