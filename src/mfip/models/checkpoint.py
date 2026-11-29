"""Portable state dictionaries for the project model (not nequip-deploy format)."""

from dataclasses import asdict
from pathlib import Path

import nequip
import numpy as np
import torch

from .config import ModelConfig
from .nequip import MultiFidelityNequIP


def _plain_scalars(value):
    """Keep checkpoint metadata compatible with torch's weights-only loader."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _plain_scalars(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_plain_scalars(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_plain_scalars(item) for item in value)
    return value


def save_member(model, path, metadata=None, *, training_state=None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        _plain_scalars({
            "format": "mf-nequip-v3",
            "nequip_version": nequip.__version__,
            "config": asdict(model.config),
            "normalization": model.normalization,
            "initialization_seed": model.initialization_seed,
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "metadata": metadata or {},
            **({"training_state": training_state} if training_state is not None else {}),
        }),
        str(path),
    )


def load_member(path, device="cpu"):
    """Load a trusted, locally generated checkpoint (torch pickle format)."""
    checkpoint = torch.load(str(path), map_location="cpu", weights_only=True)
    if checkpoint["format"] != "mf-nequip-v3":
        raise ValueError("Expected an mf-nequip-v3 checkpoint; retrain older models.")
    model = MultiFidelityNequIP(
        ModelConfig(**checkpoint["config"]),
        checkpoint["normalization"],
        seed=checkpoint["initialization_seed"],
    )
    model.load_state_dict(checkpoint["state_dict"])
    # Last checkpoints store raw weights for Adam and EMA weights for inference.
    state = checkpoint.get("training_state")
    if state is not None and state["ema"] is not None:
        from nequip.train.ema import EMAWeights
        ema = EMAWeights(model, decay=state["options"]["ema_decay"])
        ema.load_state_dict(state["ema"])
        ema.swap_parameters(model)
    return model.to(device).eval(), checkpoint["metadata"]
