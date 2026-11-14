"""Public API for multi-fidelity NequIP potentials and ensembles."""

from .data.records import FIDELITIES
from .models import Ensemble, ModelConfig, MultiFidelityNequIP, load_member, save_member
from .runs import LoadedRun, load_run
from .training import evaluate, train_ensemble, train_member
from .training.config import TrainingConfig, resolve_device

__all__ = [
    "ModelConfig",
    "FIDELITIES",
    "MultiFidelityNequIP",
    "Ensemble",
    "train_member",
    "train_ensemble",
    "evaluate",
    "save_member",
    "load_member",
    "TrainingConfig",
    "resolve_device",
    "LoadedRun",
    "load_run",
]
__version__ = "0.1.0"
