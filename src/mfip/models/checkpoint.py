"""Portable state dictionaries for the project model (not nequip-deploy format)."""

from dataclasses import asdict
from pathlib import Path

import nequip
import torch

from .config import ModelConfig
from .nequip import MultiFidelityNequIP


def save_member(model, path, metadata=None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "mf-nequip-v2",
            "nequip_version": nequip.__version__,
            "config": asdict(model.config),
            "normalization": model.normalization,
            "initialization_seed": model.initialization_seed,
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "metadata": metadata or {},
        },
        str(path),
    )


def load_member(path, device="cpu"):
    """Load a trusted, locally generated checkpoint (torch pickle format)."""
    checkpoint = torch.load(str(path), map_location="cpu", weights_only=True)
    if checkpoint["format"] != "mf-nequip-v2":
        raise ValueError("Unsupported checkpoint format")
    model = MultiFidelityNequIP(
        ModelConfig(**checkpoint["config"]),
        checkpoint["normalization"],
        seed=checkpoint["initialization_seed"],
    )
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint["metadata"]
