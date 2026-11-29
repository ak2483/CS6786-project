"""Validated training options shared by scripts and notebooks."""

import math
from dataclasses import asdict, dataclass

import torch


def validate_loss_options(loss_type, huber_delta_energy, huber_delta_force):
    if loss_type not in ("mse", "huber"):
        raise ValueError("loss_type must be mse or huber")
    for name, value in (("huber_delta_energy", huber_delta_energy),
                        ("huber_delta_force", huber_delta_force)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")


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
    batch_size: int = 5
    learning_rate: float = 0.01
    device: str = "cpu"  # Preserve existing training defaults; opt into 'auto'.
    patience: int | None = 20
    energy_weight: float = 1.0
    force_weight: float = 5.0
    loss_type: str = 'huber'
    huber_delta_energy: float = 0.15# eV/atom; inactive for MSE
    huber_delta_force: float = 0.2# eV/angstrom per component; inactive for MSE
    scheduler_factor: float | None = 0.6
    scheduler_patience: int = 5
    scheduler_min_lr: float = 1e-06

    ema_decay: float | None = 0.999
    monitor: str = 'weighted_mae'
    early_stopping_min_delta: float = 0.001
    scheduler_threshold: float = 0.2
    monitor_initial: bool = False
    gradient_clip_norm: float | None = 1.0

    member_seeds: tuple[int, ...] = (6786, 6787, 6788)
    parallel: bool = False
    log_every: int = 0

    @classmethod
    def nequip_tutorial(cls, **overrides):
        """The run_0 notebook's training strategy; model and data stay caller-supplied."""
        options = dict(ema_decay=0.999, monitor="weighted_mae", monitor_initial=False,
                       scheduler_factor=0.6, scheduler_patience=5, scheduler_threshold=0.2,
                       scheduler_min_lr=1e-6, patience=20, early_stopping_min_delta=1e-3,
                       gradient_clip_norm=1.0)
        return cls(**(options | overrides))

    def __post_init__(self):
        validate_loss_options(self.loss_type, self.huber_delta_energy, self.huber_delta_force)
        if not isinstance(self.member_seeds, (tuple, list)) or not self.member_seeds:
            raise ValueError("member_seeds must be a nonempty sequence")
        if any(type(seed) is not int or not 0 <= seed < 2**32 for seed in self.member_seeds):
            raise ValueError("member_seeds must contain integers in [0, 2**32)")
        if len(set(self.member_seeds)) != len(self.member_seeds):
            raise ValueError("member_seeds must be distinct")
        object.__setattr__(self, "member_seeds", tuple(self.member_seeds))
        if type(self.parallel) is not bool:
            raise ValueError("parallel must be bool")
        if type(self.log_every) is not int or self.log_every < 0:
            raise ValueError("log_every must be a nonnegative integer")
        if self.ema_decay is not None and not 0 < self.ema_decay < 1:
            raise ValueError("ema_decay must be None or between zero and one")
        if self.monitor not in ("loss", "weighted_mae"):
            raise ValueError("monitor must be loss or weighted_mae")
        if type(self.monitor_initial) is not bool:
            raise ValueError("monitor_initial must be a boolean")
        for value in (self.early_stopping_min_delta, self.scheduler_threshold):
            if not math.isfinite(value) or value < 0:
                raise ValueError("Stopping and scheduler thresholds must be finite and nonnegative")
        if self.gradient_clip_norm is not None and (
            not math.isfinite(self.gradient_clip_norm) or self.gradient_clip_norm <= 0
        ):
            raise ValueError("gradient_clip_norm must be None or finite and positive")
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
        """Common optimizer/strategy options; preserves the original calling API.

        Use to_member_kwargs / to_ensemble_kwargs to include execution options.
        """
        options = asdict(self)
        for key in ("member_seeds", "parallel", "log_every"):
            options.pop(key)
        options["device"] = resolve_device(self.device)
        return options

    def to_member_kwargs(self, *, seed=None) -> dict:
        """Arguments for train_member; defaults to the first configured seed."""
        seed = self.member_seeds[0] if seed is None else seed
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")
        return dict(self.to_kwargs(), seed=seed, log_every=self.log_every)

    def to_ensemble_kwargs(self) -> dict:
        """Arguments for train_ensemble, including seeds, parallelism, and logs."""
        if len(self.member_seeds) < 2:
            raise ValueError("Ensemble training needs at least two distinct member_seeds")
        return dict(self.to_kwargs(), seeds=self.member_seeds,
                    parallel=self.parallel, log_every=self.log_every)
