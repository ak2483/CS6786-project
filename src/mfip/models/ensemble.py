"""Independent member predictions and sample moments in physical units."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..data import prepare_batch
from ..data.neighbors import NeighborCache
from ..data.records import FIDELITIES
from .checkpoint import load_member, save_member


class Ensemble:
    def __init__(self, members):
        self.members = list(members)
        if len(self.members) < 2:
            raise ValueError("At least two independent members are required for sample covariance")
        if len({id(m) for m in self.members}) != len(self.members):
            raise ValueError("Members must be distinct model instances")
        if any(asdict(m.config) != asdict(self.members[0].config) for m in self.members[1:]):
            raise ValueError("All members must share a model configuration")

    @classmethod
    def load(cls, paths, device="cpu"):
        if isinstance(paths, (str, Path)):
            directory = Path(paths)
            manifest = json.loads((directory / "ensemble.json").read_text())
            if manifest["fidelities"] != list(FIDELITIES):
                raise ValueError("Checkpoint fidelity order does not match this package")
            paths = [directory / name for name in manifest["members"]]
        return cls([load_member(path, device)[0] for path in paths])

    def save(self, directory, metadata=None):
        """Save all member states plus a manifest; refuses to overwrite checkpoints."""
        directory = Path(directory)
        names = ["member_%d.pt" % i for i in range(len(self.members))]
        if any((directory / name).exists() for name in names + ["ensemble.json"]):
            raise FileExistsError("Ensemble checkpoints already exist in %s" % directory)
        metadata = metadata if metadata is not None else [{} for _ in self.members]
        if len(metadata) != len(self.members):
            raise ValueError("Expected one metadata dictionary per member")
        directory.mkdir(parents=True, exist_ok=True)
        for model, name, info in zip(self.members, names, metadata, strict=True):
            save_member(model, directory / name, info)
        (directory / "ensemble.json").write_text(
            json.dumps(
                {
                    "format": "mfip-ensemble-v1",
                    "fidelities": list(FIDELITIES),
                    "members": names,
                    "seeds": [m.initialization_seed for m in self.members],
                },
                indent=2,
            )
            + "\n"
        )

    def predict(self, geometries, batch_size=8, compute_forces=True):
        """Predict both fidelities without labels. Member order stays matched.

        energy_members [M,B,2]; energy_per_atom_members [M,B,2];
        forces_members [M,A,2,3]; covariance [B,2,2] uses ddof=1.
        atom_ptr connects A concatenated atoms to B structures. Covariances
        are per-structure; raw member arrays support later cross-input scoring.
        """
        if not geometries or batch_size < 1:
            raise ValueError("Need nonempty geometries and positive batch size")
        rows = [
            {
                k: r[k]
                for k in ("structure_id", "nsites", "atomic_numbers", "positions", "cell", "pbc")
            }
            for r in geometries
        ]
        rows = [dict(r, fidelity="pbe") for r in rows]
        all_energy, all_forces = [], []
        neighbor_cache = NeighborCache()
        for model in self.members:
            model.eval()
            energy, forces = [], []
            device = next(model.parameters()).device
            for start in range(0, len(rows), batch_size):
                batch = prepare_batch(rows[start : start + batch_size], model.config, device,
                                      neighbor_cache=neighbor_cache)
                pred = model(batch["graph"], compute_forces=compute_forces)
                energy.append(pred["energy"].detach().cpu().numpy())
                if compute_forces:
                    forces.append(pred["forces"].detach().cpu().numpy())
            all_energy.append(np.concatenate(energy))
            if compute_forces:
                all_forces.append(np.concatenate(forces))
        energy = np.stack(all_energy)
        sizes = np.array([r["nsites"] for r in rows])
        per_atom = energy / sizes[None, :, None]

        def covariance(values):
            centered = values - values.mean(axis=0)
            return np.einsum("mbf,mbg->bfg", centered, centered) / (len(self.members) - 1)

        result = {
            "structure_ids": [r["structure_id"] for r in rows],
            "fidelities": FIDELITIES,
            "atom_ptr": np.r_[0, np.cumsum(sizes)],
            "energy_members": energy,
            "energy_mean": energy.mean(axis=0),
            "energy_std": energy.std(axis=0, ddof=1),
            "energy_covariance": covariance(energy),
            "energy_per_atom_members": per_atom,
            "energy_per_atom_covariance": covariance(per_atom),
        }
        if compute_forces:
            forces = np.stack(all_forces)
            result.update(
                forces_members=forces,
                forces_mean=forces.mean(axis=0),
                forces_std=forces.std(axis=0, ddof=1),
            )
        return result
