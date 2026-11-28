"""Optimizer-step EMA and epoch-level training decisions shared by model trainers."""

import math
from contextlib import contextmanager

import torch
from nequip.train.ema import EMAWeights


class TrainingStrategy:
    """Apply a TrainingConfig to one model and optimizer; lower scores are better."""

    def __init__(self, model, optimizer, config):
        self.model = model
        self.config = config
        self.ema = None
        if config.ema_decay is not None:
            self.ema = EMAWeights(model, decay=config.ema_decay).to(next(model.parameters()).device)
            self.ema.update_parameters(model)
        self.scheduler = None
        if config.scheduler_factor is not None:
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=config.scheduler_factor,
                patience=config.scheduler_patience, min_lr=config.scheduler_min_lr,
                threshold=config.scheduler_threshold, threshold_mode="rel",
            )
        self.best = self.stop_best = float("inf")
        self.stale = 0

    def after_optimizer_step(self):
        if self.ema is not None:
            self.ema.update_parameters(self.model)

    @contextmanager
    def evaluation_weights(self):
        """Expose the same weights for scoring, checkpointing and inference."""
        if self.ema is None:
            yield
            return
        self.ema.swap_parameters(self.model)
        try:
            yield
        finally:
            self.ema.swap_parameters(self.model)

    def observe(self, score):
        """Return (save_best, stop) after one monitored epoch."""
        if not math.isfinite(score):
            raise FloatingPointError("Nonfinite selection metric")
        improved = score < self.best
        if improved:
            self.best = score
        if score < self.stop_best - self.config.early_stopping_min_delta:
            self.stop_best, self.stale = score, 0
        else:
            self.stale += 1
        if self.scheduler is not None:
            self.scheduler.step(score)
        stop = self.config.patience is not None and self.stale >= self.config.patience
        return improved, stop
