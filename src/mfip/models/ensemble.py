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
        self._write_manifest(directory, names)

    def _write_manifest(self, directory, names):
        temporary = directory / "ensemble.json.tmp"
        temporary.write_text(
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
        temporary.replace(directory / "ensemble.json")

    def extract_embeddings(self, geometries, batch_size=8):
        """Mean-pool atomic backbone scalars, then concatenate members / sqrt(M).

        Returns structure_ids [B] and embeddings [B, M * channels]. Member order
        matches this ensemble. Uses prediction graph construction; labels, heads,
        forces, PCA and per-vector normalization are not used.
        """
        from nequip.data import AtomicDataDict as K

        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        geometries = list(geometries)
        ids = [r["structure_id"] for r in geometries]
        if any(not isinstance(sid, str) or not sid for sid in ids) or len(set(ids)) != len(ids):
            raise ValueError("Embedding structure IDs must be unique nonempty strings")
        keys = ("structure_id", "nsites", "atomic_numbers", "positions", "cell", "pbc")
        rows = [dict({key: row[key] for key in keys}, fidelity="pbe") for row in geometries]
        if any(not isinstance(row["nsites"], (int, np.integer)) or row["nsites"] < 1 for row in rows):
            raise ValueError("Each structure must have a positive atom count")
        neighbor_cache = NeighborCache()
        member_features = []
        for model in self.members:
            device = next(model.parameters()).device
            width = model.backbone.irreps_out[K.NODE_FEATURES_KEY].dim
            features = []
            was_training = model.training
            model.eval()
            try:
                for start in range(0, len(rows), batch_size):
                    chunk = rows[start:start + batch_size]
                    batch = prepare_batch(chunk, model.config, device, neighbor_cache=neighbor_cache)
                    atomic = model.atomic_embeddings(batch["graph"])
                    if atomic.shape != (sum(row["nsites"] for row in chunk), width):
                        raise ValueError("Unexpected atomic embedding shape")
                    pooled = atomic.new_zeros((len(chunk), width))
                    pooled.index_add_(0, batch["graph"][K.BATCH_KEY], atomic)
                    counts = atomic.new_tensor([row["nsites"] for row in chunk])
                    pooled = pooled / counts[:, None]
                    features.append(pooled.cpu().numpy())
            finally:
                model.train(was_training)
            member_features.append(np.concatenate(features) if features else np.empty((0, width)))
        embeddings = np.concatenate(member_features, axis=1) / np.sqrt(len(self.members))
        if not np.isfinite(embeddings).all():
            raise ValueError("Nonfinite backbone embeddings")
        return {"structure_ids": np.asarray(ids, dtype=str), "embeddings": embeddings}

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
