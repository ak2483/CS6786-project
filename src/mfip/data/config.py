"""Configuration for energy references and output scales."""
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class NormalizationConfig:
    shift_method: str = "isolated_atom"
    reference_source: str = "matpes"
    fit_weighting: str = "per_atom"
    shifts: dict | None = None
    scale_method: str = "per_type_forces_rms"

    def __post_init__(self):
        if self.shift_method not in {"isolated_atom", "composition_fit", "per_atom_mean", "provided"}:
            raise ValueError("Unknown shift_method")
        if self.scale_method not in {"forces_rms", "per_type_forces_rms"}:
            raise ValueError("Unknown scale_method")
        if self.fit_weighting not in {"per_atom", "total_energy"}:
            raise ValueError("Unknown fit_weighting")
        if self.shift_method == "isolated_atom" and self.reference_source != "matpes":
            raise ValueError("Supported reference_source: 'matpes'; use 'provided' for other references")
        if self.shift_method == "provided":
            if not isinstance(self.shifts, dict):
                raise ValueError("Provide shifts as {fidelity: {element: energy}}")
        elif self.shifts is not None:
            raise ValueError("Use shift_method='provided' when supplying shifts")

    def to_kwargs(self):
        return asdict(self)
