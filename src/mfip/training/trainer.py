"""Reusable member and ensemble training on supplied records."""

import copy

import numpy as np
import torch

from ..data import combine_batches, fit_normalization, prepare_batch
from ..data.neighbors import NeighborCache
from ..models import ModelConfig, MultiFidelityNequIP
from .config import TrainingConfig
from .evaluation import evaluate
from .losses import loss_and_metrics
from .reproducibility import seed_everything


def train_member(
    records,
    config=None,
    validation_records=None,
    seed=6786,
    epochs=100,
    batch_size=8,
    learning_rate=1e-3,
    device="cpu",
    patience=300,
    energy_weight=1.0,
    force_weight=1.0,
    progress=None,
    scheduler_factor=None,
    scheduler_patience=30,
    scheduler_min_lr=1e-6,
    checkpoint_callback=None,
):
    """Fresh random initialization, Adam, gradient clipping and best-state selection.

    No hidden-label access or bootstrap. All ensemble members use the SAME
    revealed records, differing in initialization and shuffle seed. If supplied,
    validation loss selects the checkpoint; otherwise training loss does.
    """
    options = TrainingConfig(epochs, batch_size, learning_rate, device, patience,
                             energy_weight, force_weight, scheduler_factor, scheduler_patience, scheduler_min_lr)
    device = options.to_kwargs()["device"]
    if not records:
        raise ValueError("Need training records")
    seed_everything(seed)
    config = config or ModelConfig()
    norm = fit_normalization(records, config)
    model = MultiFidelityNequIP(config, norm, seed=seed).to(device)
    # Cache individual graphs, then concatenate on demand. Labels are only supplied records.
    neighbor_cache = NeighborCache()
    singles = [prepare_batch([r], config, device, neighbor_cache=neighbor_cache) for r in records]
    validation = [
        prepare_batch(validation_records[i : i + batch_size], config, device,
                      neighbor_cache=neighbor_cache)
        for i in range(0, len(validation_records or []), batch_size)
    ]
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=scheduler_factor, patience=scheduler_patience,
        min_lr=scheduler_min_lr, threshold=0.0,
    ) if scheduler_factor is not None else None)
    generator = np.random.RandomState(seed)
    history, best, best_state, stale = [], float("inf"), None, 0
    train_eval = [
        combine_batches(singles[i : i + batch_size]) for i in range(0, len(singles), batch_size)
    ]

    def measure(epoch):
        row = {"epoch": epoch, "learning_rate": optimizer.param_groups[0]["lr"], "training": evaluate(model, train_eval, energy_weight, force_weight)}
        if validation:
            row["validation"] = evaluate(model, validation, energy_weight, force_weight)
        history.append(row)
        if progress:
            progress(row)
        return row

    initial = measure(0)
    selection = "validation" if validation else "training"
    best = initial[selection]["loss"]
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    if checkpoint_callback is not None:
        checkpoint_callback(model, {"best_epoch": 0, "selection": selection, "score": best})
    if scheduler is not None:
        scheduler.step(best)
    for epoch in range(1, epochs + 1):
        model.train()
        order = generator.permutation(len(records))
        for start in range(0, len(order), batch_size):
            batch = combine_batches([singles[j] for j in order[start : start + batch_size]])
            optimizer.zero_grad(set_to_none=True)
            loss, _ = loss_and_metrics(
                model, batch, training=True, energy_weight=energy_weight, force_weight=force_weight
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            if not torch.isfinite(grad_norm):
                raise FloatingPointError("Nonfinite gradients")
            optimizer.step()
        row = measure(epoch)
        score = row[selection]["loss"]
        if score < best:
            best, best_state, stale, best_epoch = score, copy.deepcopy(model.state_dict()), 0, epoch
            if checkpoint_callback is not None:
                checkpoint_callback(model, {"best_epoch": epoch, "selection": selection, "score": best})
        else:
            stale += 1
        if scheduler is not None:
            scheduler.step(score)
        if patience is not None and stale >= patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    metadata = {
        "seed": seed,
        "best_epoch": best_epoch,
        "selection": selection,
        "epochs_requested": epochs,
        "batch_size": batch_size,
        "optimizer": "Adam",
        "learning_rate": learning_rate,
        "energy_weight": energy_weight,
        "force_weight": force_weight,
        "history": history,
        "scheduler": {"name": "ReduceLROnPlateau" if scheduler is not None else None,
                      "factor": scheduler_factor, "patience": scheduler_patience,
                      "min_lr": scheduler_min_lr, "monitor": selection + ".loss"},
        "final_learning_rate": optimizer.param_groups[0]["lr"],
        "training_queries": [[r["structure_id"], r["fidelity"]] for r in records],
    }
    return model, metadata


def train_ensemble(
    records,
    config=None,
    validation_records=None,
    seeds=(6786, 6787, 6788),
    progress=None,
    **training_options,
):
    """Train independently initialized members on the same revealed labels.

    Returns (Ensemble, member_metadata). ``progress(member_index, epoch_result)``
    is optional. Members train sequentially to keep memory use bounded.
    """
    from ..models.ensemble import Ensemble

    seeds = tuple(seeds)
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Provide at least two distinct initialization seeds")
    models, metadata = [], []
    for index, seed in enumerate(seeds):
        callback = (lambda row, i=index: progress(i, row)) if progress else None
        model, info = train_member(
            records, config, validation_records, seed=seed, progress=callback, **training_options
        )
        models.append(model)
        metadata.append(info)
    return Ensemble(models), metadata
