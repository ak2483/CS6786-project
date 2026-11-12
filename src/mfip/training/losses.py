"""Masked energy and force losses."""

import torch

from ..data.records import FIDELITIES


def loss_and_metrics(model, batch, training=False, energy_weight=1.0, force_weight=1.0):
    """Masked normalized MSE; energies per atom, forces averaged per structure."""
    y = batch["labels"]
    f, ab = y["fidelity"], y["atom_batch"]
    sizes = (y["atom_ptr"][1:] - y["atom_ptr"][:-1]).to(model.energy_scale)
    has_force = bool(y["force_mask"].any())
    pred = model(batch["graph"], f, compute_forces=has_force, create_graph=training)
    err_e = (pred["energy"] - y["energy"]) / sizes
    zero = pred["energy"].sum() * 0.0
    em = y["energy_mask"]
    loss_e = ((err_e[em] / model.energy_scale[f[em]]) ** 2).mean() if em.any() else zero
    loss_f = zero
    err_f = None
    if has_force:
        err_f = pred["forces"] - y["forces"]
        fm = y["force_mask"]
        squared = (err_f[fm] / model.force_scale[f[ab[fm]], None]).square().mean(dim=1)
        sums = sizes.new_zeros(len(sizes)).index_add(0, ab[fm], squared)
        counts = sizes.new_zeros(len(sizes)).index_add(0, ab[fm], torch.ones_like(squared))
        loss_f = (sums[counts > 0] / counts[counts > 0]).mean()
    if not em.any() and not has_force:
        raise ValueError("Batch contains no revealed labels")
    loss = energy_weight * loss_e + force_weight * loss_f
    metrics = {
        "loss": float(loss.detach()),
        "energy_loss": float(loss_e.detach()),
        "force_loss": float(loss_f.detach()),
        "energy_count": int(em.sum()),
        "force_count": int(torch.unique(ab[y["force_mask"]]).numel()),
    }
    for i, name in enumerate(FIDELITIES):
        mask = em & (f == i)
        if mask.any():
            metrics[name + "_energy_mae_meV_atom"] = float(
                err_e[mask].abs().mean().detach() * 1000.0
            )
        fm = y["force_mask"] & (f[ab] == i)
        if fm.any():
            metrics[name + "_force_mae_eV_A"] = float(err_f[fm].abs().mean().detach())
    return loss, metrics
