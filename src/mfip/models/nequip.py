"""NequIP dual-fidelity energy model; forces follow by differentiation."""

import copy

import nequip
import numpy as np
import torch
from ase.data import chemical_symbols
from nequip.data import AtomicDataDict as K
from nequip.model import NequIPGNNModel
from nequip.nn import ScalarMLP, SequentialGraphNetwork
from nequip.utils.global_state import global_state_initialized, set_global_state
from torch import nn

from ..data.records import FIDELITIES
from .config import ModelConfig


class MultiFidelityNequIP(nn.Module):
    """Actual NequIP shared interaction stack, with two separate scalar readouts."""

    def __init__(self, config=None, normalization=None, seed=None):
        super().__init__()
        if nequip.__version__ != "0.19.1":
            raise RuntimeError("This adapter targets NequIP 0.19.1; use the project environment")
        self.config = config or ModelConfig()
        c = self.config
        self.initialization_seed = int(torch.initial_seed() if seed is None else seed)
        if not global_state_initialized():
            set_global_state(allow_tf32=False)
        old_dtype = torch.get_default_dtype()
        torch.set_default_dtype(getattr(torch, c.dtype))
        try:
            base = NequIPGNNModel(
                seed=self.initialization_seed,
                model_dtype=c.dtype,
                type_names=[chemical_symbols[z] for z in c.species],
                r_max=c.cutoff,
                num_layers=c.num_layers,
                num_features=c.num_features,
                l_max=c.l_max,
                parity=True,
                num_bessels=c.num_basis,
                radial_mlp_depth=c.invariant_layers,
                radial_mlp_width=c.invariant_neurons,
                avg_num_neighbors=c.avg_num_neighbors,
                per_type_energy_scales=1.0,
                per_type_energy_shifts=0.0,
                do_derivatives=False,
            ).model.func
            trunk = {
                name: layer
                for name, layer in base.named_children()
                if name
                not in (
                    "per_atom_energy_readout",
                    "per_type_energy_scale_shift",
                    "total_energy_sum",
                )
            }
            self.backbone = SequentialGraphNetwork(trunk)
            self.heads = nn.ModuleList()
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(self.initialization_seed + 1)
                for _ in FIDELITIES:
                    self.heads.append(
                        ScalarMLP(
                            output_dim=1,
                            hidden_layers_depth=1,
                            hidden_layers_width=c.num_features,
                            nonlinearity="silu",
                            bias=False,
                            forward_weight_init=True,
                            field=K.NODE_FEATURES_KEY,
                            out_field=K.PER_ATOM_ENERGY_KEY,
                            irreps_in=self.backbone.irreps_out,
                        )
                    )
            norm = normalization or {
                "offsets": np.zeros((2, len(c.species))).tolist(),
                "energy_scale": [1.0, 1.0],
                "force_scale": [1.0, 1.0],
            }
            for key, shape in (
                ("offsets", (2, len(c.species))),
                ("energy_scale", (2,)),
                ("force_scale", (2,)),
            ):
                values = np.asarray(norm[key])
                if values.shape != shape or not np.isfinite(values).all():
                    raise ValueError("Invalid normalization: %s" % key)
                if key != "offsets" and np.any(values <= 0):
                    raise ValueError("Normalization scales must be positive")
            self.normalization = copy.deepcopy(norm)
            for key in ("offsets", "energy_scale", "force_scale"):
                self.register_buffer(key, torch.tensor(norm[key]))
        finally:
            torch.set_default_dtype(old_dtype)

    def forward(self, graph, fidelity=None, compute_forces=True, create_graph=False):
        """Return E[B,2], F[A,2,3], or selected E[B], F[A,3].

        ``fidelity`` is a length-B integer tensor. Use create_graph=True when
        training on forces. Inference enables gradients locally, so callers may
        use no_grad (but not torch.inference_mode).
        """
        with torch.enable_grad():
            data = dict(graph)  # NequIP mutates dictionaries; never cache its derived features.
            pos = data[K.POSITIONS_KEY].detach().clone().requires_grad_(compute_forces)
            data[K.POSITIONS_KEY] = pos
            features = self.backbone(data)
            atom_types = data[K.ATOM_TYPE_KEY].flatten()
            atom_batch = data[K.BATCH_KEY]
            n_graphs = graph[K.CELL_KEY].shape[0]
            atomic = torch.stack(
                [head(dict(features))[K.PER_ATOM_ENERGY_KEY].flatten() for head in self.heads],
                dim=1,
            )
            atomic = atomic * self.energy_scale + self.offsets[:, atom_types].T
            energies = pos.new_zeros((n_graphs, 2)).index_add(0, atom_batch, atomic)
            # Guarantees a differentiable zero force for isolated atoms.
            energies = energies + 0.0 * pos.sum()
            if fidelity is not None:
                energies = energies.gather(1, fidelity[:, None]).squeeze(1)
            result = {"energy": energies}
            if compute_forces:
                if fidelity is None:
                    forces = [
                        -torch.autograd.grad(
                            energies[:, f].sum(), pos, create_graph=create_graph, retain_graph=True
                        )[0]
                        for f in range(2)
                    ]
                    result["forces"] = torch.stack(forces, dim=1)
                else:
                    result["forces"] = -torch.autograd.grad(
                        energies.sum(), pos, create_graph=create_graph, retain_graph=True
                    )[0]
            return result
