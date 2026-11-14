"""Validated training options shared by scripts and notebooks."""

import math
from dataclasses import asdict, dataclass

import torch


def resolve_device(device: str = "auto") -> str:
    """Only 'auto' falls back to CPU. Explicit unavailable CUDA raises an error."""
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    target = torch.device(device)
    if target.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; select 'cpu' or 'auto'")
        if target.index is not None and target.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device index is unavailable: {device}")
    return str(target)


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 100
    batch_size: int = 8
    learning_rate: float = 1e-3
    device: str = "cpu"  # Preserve existing training defaults; opt into 'auto'.
    patience: int | None = 300
    energy_weight: float = 1.0
    force_weight: float = 1.0
    scheduler_factor: float | None = None
    scheduler_patience: int = 30
    scheduler_min_lr: float = 1e-6

    def __post_init__(self):
        if self.scheduler_factor is not None and not 0 < self.scheduler_factor < 1:
            raise ValueError("scheduler_factor must be None or between zero and one")
        if type(self.scheduler_patience) is not int or self.scheduler_patience < 0:
            raise ValueError("scheduler_patience must be a nonnegative integer")
        if not math.isfinite(self.scheduler_min_lr) or self.scheduler_min_lr < 0:
            raise ValueError("scheduler_min_lr must be finite and nonnegative")
        if self.scheduler_factor is not None and self.scheduler_min_lr > self.learning_rate:
            raise ValueError("scheduler_min_lr cannot exceed initial learning rate")
        for name in ("epochs", "batch_size"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.patience is not None and (type(self.patience) is not int or self.patience < 1):
            raise ValueError("patience must be None or a positive integer")
        for name in ("learning_rate", "energy_weight", "force_weight"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a finite number")
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.learning_rate == 0 or self.energy_weight + self.force_weight == 0:
            raise ValueError("Need positive learning rate and at least one positive loss weight")
        if not isinstance(self.device, str):
            raise ValueError("device must be a string")
        if self.device != "auto":
            torch.device(self.device)  # Syntax only; config inspection needs no GPU.

    def to_kwargs(self) -> dict:
        options = asdict(self)
        options["device"] = resolve_device(self.device)
        return options
