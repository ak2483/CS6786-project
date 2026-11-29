"""Reusable member and ensemble training on supplied records."""

import copy
from pathlib import Path

import numpy as np
import torch

from ..data import combine_batches, fit_normalization, prepare_batch
from ..data.neighbors import NeighborCache
from ..models import ModelConfig, MultiFidelityNequIP
from .reporting import prepare_run_dir, report_epoch, save_checkpoint
from .restart import restore, training_state
from .config import TrainingConfig
from .strategy import TrainingStrategy
from .evaluation import evaluate
from .losses import loss_and_metrics
from .reproducibility import seed_everything


def best_info(epoch, selection, monitor, score, ema_decay, **loss_options):
    return {"best_epoch": epoch, "selection": selection, "monitor": monitor,
            "score": score, "ema_decay": ema_decay, **loss_options}


def train_member(
    records,
    config=None,
    validation_records=None,
    seed=6786,
    epochs=100,
    batch_size=5,
    learning_rate=0.01,
    device="cpu",
    patience=20,
    energy_weight=1.0,
    force_weight=5.0,
    progress=None,
    scheduler_factor=0.6,
    scheduler_patience=5,
    scheduler_min_lr=1e-06,
    checkpoint_callback=None,
    *,
    ema_decay=0.999,
    monitor='weighted_mae',
    early_stopping_min_delta=0.001,
    scheduler_threshold=0.2,
    monitor_initial=False,
    gradient_clip_norm=1.0,
    run_dir=None,
    log_every=0,
    resume_from=None,
    normalization=None,
    step_callback=None,
    loss_type='huber',
    huber_delta_energy=0.15,
    huber_delta_force=0.2,
):
    """Fresh random initialization, Adam, gradient clipping and best-state selection.

    No hidden-label access or bootstrap. All ensemble members use the SAME
    revealed records, differing in initialization and shuffle seed. If supplied,
    the validation monitor selects the checkpoint; otherwise the training monitor does.
    With run_dir, write metrics.csv every epoch and best.pt on each improvement.
    last.pt stores the latest completed epoch, optimizer, EMA and restart state.
    To continue, pass resume_from=previous_last with a fresh run_dir and total epochs.
    Epoch 0 records the untrained model. log_every sets the print interval (0 is silent).
    Pass fit_normalization(...) as normalization to choose reference/scale methods.
    By default use MatPES isolated-atom shifts and training force RMS scales
    computed separately for each element and fidelity.
    Optional step_callback receives detached step diagnostics without changing updates.
    loss_type selects NequIP MSE or standard Huber; Huber thresholds apply to
    energy errors in eV/atom and force-component errors in eV/angstrom.
    """
    options = TrainingConfig(
        epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, device=device,
        patience=patience, energy_weight=energy_weight, force_weight=force_weight,
        scheduler_factor=scheduler_factor, scheduler_patience=scheduler_patience,
        scheduler_min_lr=scheduler_min_lr, ema_decay=ema_decay, monitor=monitor,
        early_stopping_min_delta=early_stopping_min_delta, scheduler_threshold=scheduler_threshold,
        monitor_initial=monitor_initial, gradient_clip_norm=gradient_clip_norm,
        loss_type=loss_type, huber_delta_energy=huber_delta_energy,
        huber_delta_force=huber_delta_force,
    )
    loss_options = dict(loss_type=loss_type, huber_delta_energy=huber_delta_energy,
                        huber_delta_force=huber_delta_force)
    device = options.to_kwargs()["device"]
    if not records:
        raise ValueError("Need training records")
    if not isinstance(log_every, int) or log_every < 0:
        raise ValueError("log_every must be a nonnegative integer")
    seed_everything(seed)
    config = config or ModelConfig()
    norm = fit_normalization(records, config) if normalization is None else normalization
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
    strategy = TrainingStrategy(model, optimizer, options)
    generator = np.random.RandomState(seed)
    history = []
    best_state, best_epoch = None, None
    selection = "validation" if validation else "training"
    train_eval = [
        combine_batches(singles[i : i + batch_size]) for i in range(0, len(singles), batch_size)
    ]

    if run_dir is not None or resume_from is not None:
        inputs = {name: [(r["structure_id"], r["fidelity"]) for r in rows]
                  for name, rows in (("training", records), ("validation", validation_records or []))}
    start_epoch = 0
    if resume_from is not None:
        prior, history, best_state = restore(resume_from, model, optimizer, strategy, generator, inputs)
        start_epoch, best_epoch = prior["epoch"], prior["best_epoch"]
    if run_dir is not None:
        run_dir = prepare_run_dir(run_dir)
        if resume_from is not None:
            for row in history:
                report_epoch(row, run_dir, 0, selection, monitor)
            if best_state is not None:
                current = copy.deepcopy(model.state_dict())
                model.load_state_dict(best_state)
                save_checkpoint(model, run_dir / "best.pt", best_info(best_epoch, selection, monitor,
                                                                      strategy.best, ema_decay, **loss_options))
                model.load_state_dict(current)

    def measure(epoch):
        nonlocal best_state, best_epoch
        row = {"epoch": epoch, "learning_rate": optimizer.param_groups[0]["lr"]}
        # Training diagnostics use raw weights when a separate validation set exists.
        if validation:
            row["training"] = evaluate(model, train_eval, energy_weight, force_weight, **loss_options)
        with strategy.evaluation_weights():
            row[selection] = evaluate(model, validation or train_eval, energy_weight, force_weight, **loss_options)
            history.append(row)
            report_epoch(row, run_dir, log_every, selection, monitor)
            if progress:
                progress(row)
            if epoch == 0 and not monitor_initial:
                return False
            score = row[selection][monitor]
            improved, stop = strategy.observe(score)
            if improved:
                best_state, best_epoch = copy.deepcopy(model.state_dict()), epoch
                info = best_info(epoch, selection, monitor, score, ema_decay, **loss_options)
                if run_dir is not None:
                    save_checkpoint(model, run_dir / "best.pt", info)
                if checkpoint_callback is not None:
                    checkpoint_callback(model, info)
        if run_dir is not None and epoch > 0:
            info = {"epoch": epoch, **best_info(best_epoch, selection, monitor, score, ema_decay, **loss_options),
                    "best_score": strategy.best}
            state = training_state(model, optimizer, strategy, generator, best_state, history, inputs, stop)
            save_checkpoint(model, run_dir / "last.pt", info, state)
        return stop

    if resume_from is None:
        measure(0)
    for epoch in range(start_epoch + 1, epochs + 1):
        model.train()
        order = generator.permutation(len(records))
        for start in range(0, len(order), batch_size):
            batch = combine_batches([singles[j] for j in order[start : start + batch_size]])
            optimizer.zero_grad(set_to_none=True)
            loss, step_metrics = loss_and_metrics(
                model, batch, training=True, energy_weight=energy_weight, force_weight=force_weight,
                **loss_options,
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            loss.backward()
            max_norm = float("inf") if gradient_clip_norm is None else gradient_clip_norm
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm, error_if_nonfinite=True)
            if step_callback is not None:
                parameters = [p for p in model.parameters() if p.requires_grad]
                before = [p.detach().clone() for p in parameters]
                parameter_norm = torch.linalg.vector_norm(torch.stack([p.norm() for p in before]))
            optimizer.step()
            strategy.after_optimizer_step()
            if step_callback is not None:
                with torch.no_grad():
                    update_norm = torch.linalg.vector_norm(torch.stack([
                        (p - old).norm() for p, old in zip(parameters, before)
                    ]))
                queries = [(records[j]["structure_id"], records[j]["fidelity"])
                           for j in order[start : start + batch_size]]
                step_callback({
                    "epoch": epoch,
                    "step": (epoch - 1) * ((len(records) + batch_size - 1) // batch_size)
                            + start // batch_size + 1,
                    "learning_rate": optimizer.param_groups[0]["lr"],
                    "loss": step_metrics["loss"],
                    "energy_loss": step_metrics["energy_loss"],
                    "force_loss": step_metrics["force_loss"],
                    "energy_mse": step_metrics["energy_mse"],
                    "force_mse": step_metrics["force_mse"],
                    "loss_type": loss_type,
                    "huber_energy_tail_fraction": step_metrics["huber_energy_tail_fraction"],
                    "huber_force_tail_fraction": step_metrics["huber_force_tail_fraction"],
                    "gradient_clip_norm": gradient_clip_norm,
                    "gradient_was_clipped": gradient_clip_norm is not None and float(grad_norm) > gradient_clip_norm,
                    "grad_norm_before_clip": float(grad_norm),
                    "parameter_norm_before_step": float(parameter_norm),
                    "update_norm": float(update_norm),
                    "relative_update_norm": float(update_norm / parameter_norm.clamp_min(1e-30)),
                    "pbe_count": sum(f == "pbe" for _, f in queries),
                    "r2scan_count": sum(f == "r2scan" for _, f in queries),
                    "queries": queries,
                })
        if measure(epoch):
            break
    model.load_state_dict(best_state)
    model.eval()
    metadata = {
        **loss_options,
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
        "ema_decay": ema_decay,
        "monitor": monitor,
        "best_score": strategy.best,
        "early_stopping_min_delta": early_stopping_min_delta,
        "patience": patience,
        "monitor_initial": monitor_initial,
        "gradient_clip_norm": gradient_clip_norm,
        "scheduler": {"name": "ReduceLROnPlateau" if strategy.scheduler is not None else None,
                      "factor": scheduler_factor, "patience": scheduler_patience,
                      "min_lr": scheduler_min_lr, "threshold": scheduler_threshold, "monitor": selection + "." + monitor},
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
    *,
    run_dir=None,
    parallel=False,
    **training_options,
):
    """Train independently initialized members on the same revealed labels.

    Returns (Ensemble, member_metadata). ``progress(member_index, epoch_result)``
    is optional and runs in the caller. With parallel=True, use one spawned process
    per seed on the same CUDA device and a fresh run_dir. Each member writes its
    metrics.csv, best.pt and last.pt under member_<index>. Results follow seed order.
    In standalone scripts call parallel training inside an if __name__ == "__main__" guard.
    """
    from ..models.ensemble import Ensemble

    seeds = tuple(seeds)
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Provide at least two distinct initialization seeds")
    if parallel:
        from .parallel import train_on_one_gpu
        return train_on_one_gpu(records, config, validation_records, seeds, progress,
                                run_dir, training_options)
    models, metadata = [], []
    for index, seed in enumerate(seeds):
        callback = (lambda row, i=index: progress(i, row)) if progress else None
        model, info = train_member(
            records, config, validation_records, seed=seed, progress=callback,
            run_dir=Path(run_dir) / f"member_{index}" if run_dir is not None else None,
            **training_options,
        )
        models.append(model)
        metadata.append(info)
    return Ensemble(models), metadata
