"""NequIP model hyperparameters."""

from dataclasses import dataclass


@dataclass
class ModelConfig:
    # Atom types and backbone defaults follow the run_0 PBE reference experiment.
    species: tuple = (13, 20, 31, 32, 72, 49, 19, 3, 12, 11, 8, 14, 50, 22, 30, 40)
    cutoff: float = 5.0
    num_layers: int = 3
    num_features: int = 32
    l_max: int = 1
    num_basis: int = 8
    invariant_layers: int = 2
    invariant_neurons: int = 64
    # Mean neighbor count in the reference training split at 5 angstrom.
    avg_num_neighbors: float = 38.187961985216475
    dtype: str = "float32"
    parity: bool = False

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
