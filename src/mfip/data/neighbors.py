"""Per-operation neighbor topology cache; never caches labels or autograd tensors."""

import hashlib

import ase
import numpy as np
from ase.neighborlist import neighbor_list


class NeighborCache:
    """Keyed by actual geometry and cutoff, not ID/fidelity or model weights.

    Create one per train/predict operation, then discard it. Changing positions,
    species, cell, PBC or cutoff always produces a new key. Returned arrays are
    read-only. Tensor construction and force gradients remain outside the cache.
    """

    def __init__(self):
        self._entries = {}

    def get(self, row, cutoff):
        digest = hashlib.sha256(np.float64(cutoff).tobytes())
        for key, dtype in [
            ("atomic_numbers", np.int64), ("positions", np.float64),
            ("cell", np.float64), ("pbc", np.bool_),
        ]:
            values = np.ascontiguousarray(row[key], dtype=dtype)
            digest.update(str(values.shape).encode())
            digest.update(values.tobytes())
        key = digest.digest()
        if key not in self._entries:
            atoms = ase.Atoms(numbers=row["atomic_numbers"], positions=row["positions"],
                              cell=row["cell"], pbc=row["pbc"])
            result = neighbor_list("ijS", atoms, cutoff, self_interaction=False)
            for value in result:
                value.flags.writeable = False
            self._entries[key] = result
        return self._entries[key]
