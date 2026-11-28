"""Geometry-only MatPES query cost proxies, in arbitrary units (not seconds)."""

from dataclasses import asdict, dataclass
import math
from types import MappingProxyType

import numpy as np

# MatPES PBE_64 selections: Li_sv, O, Na_pv, Mg_pv, Al, Si, K_sv,
# Ca_sv, Ti_pv, Zn, Ga_d, Ge_d, Zr_sv, In_d, Sn_d, Hf_pv.
# ZVAL: https://vasp.at/wiki/Available_pseudopotentials
MATPES_ZVAL = MappingProxyType({
    3: 3, 8: 6, 11: 7, 12: 8, 13: 3, 14: 4, 19: 9, 20: 10,
    22: 10, 30: 12, 31: 13, 32: 14, 40: 12, 49: 13, 50: 14, 72: 10,
})


@dataclass(frozen=True)
class CostModel:
    """One fixed configuration shared by acquisition and oracle accounting.

    uniform: 1 for every structure-fidelity query (debug/query-count budget).
    Ignores geometry and fidelity multipliers.
    fidelity_only: rho_f; structure_aware: rho_f * Nk * Ne**0.636 * V**1.342.
    Nk is the full mesh, not the irreducible mesh. Cells are in angstrom.
    Fixed ENCUT and the hardware prefactor are omitted. The exponents are an
    external r2SCAN timing approximation; the fidelity ratio is an assumption.
    No DFT labels are read. Structure-aware mode supports neutral, fully periodic
    structures containing the 16 elements in this project's MatPES subset.
    """

    method: str = "structure_aware"
    pbe_cost: float = 1.0
    r2scan_cost: float = 4.0
    kspacing: float = 0.22
    electron_exponent: float = 0.636
    volume_exponent: float = 1.342
    kpoint_exponent: float = 1.0

    def __post_init__(self):
        if self.method not in ("uniform", "fidelity_only", "structure_aware"):
            raise ValueError("Unknown cost method")
        for name in ("pbe_cost", "r2scan_cost", "kspacing"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("electron_exponent", "volume_exponent", "kpoint_exponent"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")

    def descriptors(self, geometry):
        """Reconstruct input-size descriptors from the original calculation cell."""
        numbers = np.asarray(geometry["atomic_numbers"])
        if (numbers.ndim != 1 or numbers.size == 0
                or not np.issubdtype(numbers.dtype, np.integer)
                or numbers.size != geometry["nsites"]):
            raise ValueError("Expected integer atomic_numbers matching nsites")
        missing = sorted(set(numbers.tolist()) - MATPES_ZVAL.keys())
        if missing:
            raise ValueError(f"Missing MatPES ZVAL for atomic numbers: {missing}")
        pbc = np.asarray(geometry["pbc"])
        if pbc.shape != (3,) or not np.all(pbc == True):
            raise ValueError("Structure-aware cost requires a fully periodic cell")
        if geometry.get("charge", 0) != 0:
            raise ValueError("Structure-aware cost currently requires neutral structures")
        cell = np.asarray(geometry["cell"], dtype=float)
        if cell.shape != (3, 3) or not np.isfinite(cell).all():
            raise ValueError("Expected a finite 3x3 cell")
        volume = float(abs(np.linalg.det(cell)))
        if not math.isfinite(volume) or volume <= 0:
            raise ValueError("Cell must have positive finite volume")
        # Reciprocal vectors include 2*pi; VASP KSPACING uses ceiling.
        reciprocal = 2 * np.pi * np.linalg.inv(cell).T
        mesh = np.maximum(1, np.ceil(np.linalg.norm(reciprocal, axis=1) / self.kspacing))
        if not np.isfinite(mesh).all():
            raise ValueError("Nonfinite k-point mesh")
        mesh = tuple(int(n) for n in mesh)
        return {"n_electrons": sum(MATPES_ZVAL[int(z)] for z in numbers),
                "volume_A3": volume, "kmesh": mesh,
                "n_kpoints_full": math.prod(mesh)}

    def __call__(self, geometry, fidelity):
        if fidelity not in ("pbe", "r2scan"):
            raise ValueError(f"Unknown fidelity: {fidelity}")
        if self.method == "uniform":
            return 1.0
        rho = self.pbe_cost if fidelity == "pbe" else self.r2scan_cost
        if self.method == "fidelity_only":
            return float(rho)
        d = self.descriptors(geometry)
        value = (rho * d["n_kpoints_full"] ** self.kpoint_exponent
                 * d["n_electrons"] ** self.electron_exponent
                 * d["volume_A3"] ** self.volume_exponent)
        if not math.isfinite(value) or value <= 0:
            raise ValueError("Cost must be finite and positive")
        return float(value)

    def to_dict(self):
        """Persist the full definition, including units and reference-table version."""
        return {"definition": "matpes_cost_v1", "units": "arbitrary", **asdict(self)}
