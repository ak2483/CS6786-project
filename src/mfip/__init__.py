"""Multi-fidelity interatomic potentials and ensemble training."""

from importlib import import_module

from .data.records import FIDELITIES

_MODULES = {
    "ModelConfig": ".models", "Ensemble": ".models", "MultiFidelityNequIP": ".models",
    "save_member": ".models", "load_member": ".models",
    "LoadedRun": ".runs", "load_run": ".runs",
    "InferenceConfig": ".inference",
    "TrainingConfig": ".training", "resolve_device": ".training",
    "evaluate": ".training", "train_ensemble": ".training", "train_member": ".training",
}


def __getattr__(name):
    if name not in _MODULES:
        raise AttributeError(name)
    value = getattr(import_module(_MODULES[name], __name__), name)
    globals()[name] = value
    return value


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
    "InferenceConfig",
    "resolve_device",
    "LoadedRun",
    "load_run",
]
__version__ = "0.1.0"
