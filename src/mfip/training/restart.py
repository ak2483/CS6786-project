"""Epoch-boundary state needed to continue a member in a fresh output directory."""

import random
from dataclasses import asdict

import numpy as np
import torch


def pack_rng(generator):
    name, keys, position, gaussian, cached = generator.get_state()
    return name, keys.tolist(), position, gaussian, cached


def unpack_rng(state):
    name, keys, position, gaussian, cached = state
    return name, np.asarray(keys, dtype=np.uint32), position, gaussian, cached


def training_state(model, optimizer, strategy, generator, best_state, history, inputs, stopped):
    device = next(model.parameters()).device
    return {
        "options": asdict(strategy.config), "inputs": inputs, "history": history,
        "optimizer": optimizer.state_dict(),
        "scheduler": strategy.scheduler.state_dict() if strategy.scheduler is not None else None,
        "ema": strategy.ema.state_dict() if strategy.ema is not None else None,
        "best_state": best_state, "best": strategy.best, "stop_best": strategy.stop_best,
        "stale": strategy.stale, "stopped": stopped, "shuffle_rng": pack_rng(generator),
        "torch_rng": torch.get_rng_state(), "python_rng": random.getstate(),
        "numpy_rng": pack_rng(np.random),
        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore(path, model, optimizer, strategy, generator, inputs):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != "mf-nequip-v3":
        raise ValueError("Resume requires an mf-nequip-v3 last.pt checkpoint.")
    state = payload.get("training_state")
    if state is None:
        raise ValueError("Resume from last.pt, which includes optimizer and training state.")
    if payload["normalization"] != model.normalization:
        raise ValueError("Normalization must match last.pt; start a fresh run after changing shifts/scales.")
    options = asdict(strategy.config)
    if (payload["config"] != asdict(model.config) or state["inputs"] != inputs
            or payload["initialization_seed"] != model.initialization_seed
            or any(state["options"][k] != v for k, v in options.items() if k not in ("epochs", "device"))):
        raise ValueError("Model, seed, records in order and training options must match last.pt.")
    if state["stopped"] or strategy.config.epochs <= payload["metadata"]["epoch"]:
        raise ValueError("Training already stopped or reached the requested total epoch count.")
    model.load_state_dict(payload["state_dict"])
    optimizer.load_state_dict(state["optimizer"])
    if strategy.scheduler is not None:
        strategy.scheduler.load_state_dict(state["scheduler"])
    if strategy.ema is not None:
        strategy.ema.load_state_dict(state["ema"])
    strategy.best, strategy.stop_best, strategy.stale = state["best"], state["stop_best"], state["stale"]
    generator.set_state(unpack_rng(state["shuffle_rng"]))
    torch.set_rng_state(state["torch_rng"])
    random.setstate(state["python_rng"])
    np.random.set_state(unpack_rng(state["numpy_rng"]))
    device = next(model.parameters()).device
    if state["cuda_rng"] is not None and device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda_rng"], device)
    return payload["metadata"], state["history"], state["best_state"]
