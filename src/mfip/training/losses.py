"""NequIP energy/force loss on the revealed fidelity labels."""

import torch
from nequip.data import AtomicDataDict as K
from nequip.train import EnergyForceLoss, HuberLoss, MetricsManager
from nequip.data.modifier import PerAtomModifier

from ..data.records import FIDELITIES
from .config import validate_loss_options


def loss_and_metrics(model, batch, training=False, energy_weight=1.0, force_weight=1.0,
                     *, loss_type="mse", huber_delta_energy=0.15, huber_delta_force=0.20):
    """NequIP MSE or standard Huber on per-atom energy and force components.

    Huber is 0.5*r**2 below delta and delta*(abs(r)-0.5*delta) above it.
    Energy delta is in eV/atom; force delta is in eV/angstrom. No extra scaling
    or normalization by delta is applied. Physical MAE metrics are unchanged.
    """
    validate_loss_options(loss_type, huber_delta_energy, huber_delta_force)
    if energy_weight < 0 or force_weight < 0 or energy_weight + force_weight <= 0:
        raise ValueError("Loss weights must be nonnegative with a positive sum")
    y = batch["labels"]
    fidelity, atom_batch = y["fidelity"], y["atom_batch"]
    em, fm = y["energy_mask"], y["force_mask"]
    has_energy, has_force = bool(em.any()), bool(fm.any())
    if not (has_energy or has_force):
        raise ValueError("Batch contains no revealed labels")

    pred = model(batch["graph"], fidelity, compute_forces=has_force, create_graph=training)
    sizes = batch["graph"][K.NUM_NODES_KEY]
    energy, target_energy, n = pred["energy"][em], y["energy"][em], sizes[em]
    target_forces = y["forces"][fm]
    # An absent modality contributes zero at its configured weight. NequIP
    # requires a nonempty tensor for each batch MSE; counts below use real labels.
    if not has_energy:
        energy = target_energy = pred["energy"].new_zeros(1)
        n = sizes.new_ones(1)
    if has_force:
        forces = pred["forces"][fm]
    else:
        forces = target_forces = pred["energy"].new_zeros((1, 3))

    energy_key, force_key = f"per_atom_energy_{loss_type}", f"forces_{loss_type}"
    if loss_type == "mse":
        criterion = EnergyForceLoss(
            per_atom_energy=True,
            coeffs={K.TOTAL_ENERGY_KEY: energy_weight, K.FORCE_KEY: force_weight},
        )
    else:
        criterion = MetricsManager([
            {"name": energy_key, "field": PerAtomModifier(K.TOTAL_ENERGY_KEY),
             "coeff": energy_weight, "metric": HuberLoss(delta=huber_delta_energy)},
            {"name": force_key, "field": K.FORCE_KEY,
             "coeff": force_weight, "metric": HuberLoss(delta=huber_delta_force)},
        ])
    criterion = criterion.to(energy.device)
    values = criterion(
        {K.NUM_NODES_KEY: n, K.TOTAL_ENERGY_KEY: energy, K.FORCE_KEY: forces},
        {K.NUM_NODES_KEY: n, K.TOTAL_ENERGY_KEY: target_energy, K.FORCE_KEY: target_forces},
    )
    loss = values["weighted_sum"]
    metrics = {
        "loss": float(loss.detach()),
        "energy_loss": float(values[energy_key].detach()),
        "force_loss": float(values[force_key].detach()),
        "energy_mse": float((((energy-target_energy)/n).square().mean()).detach()),
        "force_mse": float(((forces-target_forces).square().mean()).detach()),
        "huber_energy_tail_fraction": (float((((energy-target_energy)/n).detach().abs() > huber_delta_energy).double().mean())
                                       if loss_type == "huber" and has_energy else 0.0),
        "huber_force_tail_fraction": (float(((forces-target_forces).detach().abs() > huber_delta_force).double().mean())
                                      if loss_type == "huber" and has_force else 0.0),
        "energy_count": int(em.sum()),
        "force_count": int(torch.unique(atom_batch[fm]).numel()),
        "force_component_count": int(fm.sum()) * 3,
    }
    if has_energy:
        metrics["total_energy_mae_eV"] = float((energy - target_energy).detach().abs().mean())
    if has_force:
        metrics["force_mae_eV_A"] = float((forces - target_forces).detach().abs().mean())
    for i, name in enumerate(FIDELITIES):
        mask = em & (fidelity == i)
        if mask.any():
            error = (pred["energy"][mask] - y["energy"][mask]) / sizes[mask]
            metrics[name + "_energy_mae_eV_atom"] = float(error.detach().abs().mean())
        mask = fm & (fidelity[atom_batch] == i)
        if mask.any():
            error = pred["forces"][mask] - y["forces"][mask]
            metrics[name + "_force_mae_eV_A"] = float(error.detach().abs().mean())
    return loss, metrics
