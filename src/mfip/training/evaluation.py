"""Evaluation on explicitly supplied labeled batches."""

import numpy as np

from ..data.records import FIDELITIES, collate_records
from .losses import loss_and_metrics


def evaluate(model, batches, energy_weight=1.0, force_weight=1.0, *,
             loss_type="mse", huber_delta_energy=0.15, huber_delta_force=0.20):
    """Aggregate masked losses independently of evaluation batch boundaries."""
    model.eval()
    energy_sum, force_sum, energy_count, force_count = 0.0, 0.0, 0, 0
    energy_mse_sum = force_mse_sum = 0.0
    energy_abs_sum = force_abs_sum = 0.0
    n_records = 0
    totals, counts = {}, {}
    for batch in batches:
        loss, metrics = loss_and_metrics(
            model, batch, energy_weight=energy_weight, force_weight=force_weight,
            loss_type=loss_type, huber_delta_energy=huber_delta_energy,
            huber_delta_force=huber_delta_force,
        )
        y = batch["labels"]
        n = len(batch["structure_ids"])
        energy_sum += metrics["energy_loss"] * metrics["energy_count"]
        force_sum += metrics["force_loss"] * metrics["force_component_count"]
        energy_mse_sum += metrics["energy_mse"] * metrics["energy_count"]
        force_mse_sum += metrics["force_mse"] * metrics["force_component_count"]
        energy_count += metrics["energy_count"]
        force_count += metrics["force_component_count"]
        energy_abs_sum += metrics.get("total_energy_mae_eV", 0.0) * metrics["energy_count"]
        force_abs_sum += metrics.get("force_mae_eV_A", 0.0) * metrics["force_component_count"]
        n_records += n
        for i, name in enumerate(FIDELITIES):
            for suffix, count in [
                ("_energy_mae_eV_atom", int((y["energy_mask"] & (y["fidelity"] == i)).sum())),
                (
                    "_force_mae_eV_A",
                    int((y["force_mask"] & (y["fidelity"][y["atom_batch"]] == i)).sum()) * 3,
                ),
            ]:
                key = name + suffix
                if count:
                    totals[key] = totals.get(key, 0.0) + metrics[key] * count
                    counts[key] = counts.get(key, 0) + count
    if not n_records:
        raise ValueError("Empty evaluation data")
    energy_loss = energy_sum / max(energy_count, 1)
    force_loss = force_sum / max(force_count, 1)
    total_loss = (energy_weight * energy_loss + force_weight * force_loss) / (energy_weight + force_weight)
    result = {k: totals[k] / counts[k] for k in totals}
    terms = []
    if energy_count:
        result["total_energy_mae_eV"] = energy_abs_sum / energy_count
        terms.append(result["total_energy_mae_eV"])
    if force_count:
        result["force_mae_eV_A"] = force_abs_sum / force_count
        terms.append(result["force_mae_eV_A"])
    result.update(loss=total_loss, weighted_mae=sum(terms) / len(terms),
                  energy_loss=energy_loss, force_loss=force_loss,
                  energy_mse=energy_mse_sum / max(energy_count, 1),
                  force_mse=force_mse_sum / max(force_count, 1))
    return result


def evaluate_ensemble(ensemble, records, batch_size=8):
    """Physical MAE/RMSE of the ensemble mean on supplied, possibly partial labels.

    Energy errors are per atom (eV/atom); force errors average labeled Cartesian
    components (eV/angstrom). Predict in chunks to bound memory usage.
    """
    if not records or batch_size < 1:
        raise ValueError("Need labeled records and a positive batch size")
    totals = {}
    for start in range(0, len(records), batch_size):
        rows = records[start : start + batch_size]
        labels = collate_records(rows)
        pred = ensemble.predict(rows, batch_size, compute_forces=bool(labels["force_mask"].any()))
        sizes = np.diff(labels["atom_ptr"])
        for i, fidelity in enumerate(FIDELITIES):
            energy_mask = labels["energy_mask"] & (labels["fidelity"] == i)
            force_mask = labels["force_mask"] & (labels["fidelity"][labels["atom_batch"]] == i)
            errors = {}
            if energy_mask.any():
                errors["energy_eV_atom"] = (
                    (pred["energy_mean"][energy_mask, i] - labels["energy"][energy_mask])
                    / sizes[energy_mask]
                )
            if force_mask.any():
                errors["force_eV_A"] = (
                    pred["forces_mean"][force_mask, i] - labels["forces"][force_mask]
                ).ravel()
            for quantity, error in errors.items():
                total = totals.setdefault((fidelity, quantity), [0.0, 0.0, 0])
                total[0] += float(np.abs(error).sum())
                total[1] += float(np.square(error).sum())
                total[2] += int(error.size)
    if not totals:
        raise ValueError("Evaluation records contain no labels")
    return {
        f"{fidelity}_{quantity}": {
            "mae": absolute / count,
            "rmse": float(np.sqrt(squared / count)),
            "count": count,
        }
        for (fidelity, quantity), (absolute, squared, count) in totals.items()
    }
