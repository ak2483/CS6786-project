"""Execution settings for predictions and feature extraction."""
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class InferenceConfig:
    prediction_batch_size: int = 8
    embedding_batch_size: int = 8
    device: str = "auto"

    def __post_init__(self):
        for name in ("prediction_batch_size", "embedding_batch_size"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(self.device, str):
            raise ValueError("device must be a string")
        if self.device != "auto":
            torch.device(self.device)  # Validate syntax without requiring a GPU.

    def resolved_device(self) -> str:
        from .training.config import resolve_device
        return resolve_device(self.device)
