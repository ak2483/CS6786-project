"""Repository-specific experiment wiring; deliberately outside the mfip package."""

import copy
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import nequip
import numpy as np
import torch
import yaml

from mfip import FIDELITIES, Ensemble, ModelConfig, TrainingConfig, save_member, train_member
from training_data import Benchmark

DEFAULTS = {
    "data_root": ".",
    "output": "outputs/seed_ensemble",
    "run_id": "run_0",
    "mode": "seed",
    "pilot_structures": 4,
    "member_seeds": [6786, 6787, 6788],
    "threads": 2,
    "model": asdict(ModelConfig()),
    "training": asdict(TrainingConfig()),
}


def resolve_config(raw):
    """Validate settings and resolve data/output paths against the repository root."""
    if not isinstance(raw, dict):
        raise ValueError("Configuration must be a mapping")
    unknown = set(raw) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown experiment settings: {sorted(unknown)}")
    config = copy.deepcopy(DEFAULTS)
    for key, value in raw.items():
        if key in ("model", "training"):
            if not isinstance(value, dict) or set(value) - set(DEFAULTS[key]):
                raise ValueError(f"Unknown or invalid {key} settings")
            config[key].update(value)
        else:
            config[key] = value
    if config["mode"] not in ("seed", "pilot"):
        raise ValueError("mode must be seed or pilot")
    if config["run_id"] not in ("run_0", "run_1", "run_2"):
        raise ValueError("Unknown benchmark run_id")
    for name in ("threads", "pilot_structures"):
        if type(config[name]) is not int or config[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    seeds = config["member_seeds"]
    if (
        not isinstance(seeds, (list, tuple))
        or len(seeds) < 2
        or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("Provide at least two distinct integer seeds in [0, 2**32)")
    config["training"] = asdict(TrainingConfig(**config["training"]))
    config["model"] = asdict(ModelConfig(**config["model"]))
    # Use only standard YAML/JSON types in the resolved snapshot.
    config["model"]["species"] = list(config["model"]["species"])
    config["member_seeds"] = list(seeds)
    for key in ("data_root", "output"):
        config[key] = str((ROOT / config[key]).resolve())
    return config


def load_config(path):
    with Path(path).open(encoding="utf-8") as handle:
        return resolve_config(yaml.safe_load(handle))


def select_records(benchmark, config):
    """Use revealed seed labels only; pilot runs never open validation or test."""
    oracle = benchmark.make_oracle(config["run_id"])
    records = oracle.training_records()
    if config["mode"] == "pilot":
        unique = {r["structure_id"]: r for r in records}
        ordered = sorted(unique.values(), key=lambda r: (r["nsites"], r["structure_id"]))
        picked, systems = [], set()
        for row in ordered:
            if row["chemical_system"] not in systems:
                picked.append(row["structure_id"])
                systems.add(row["chemical_system"])
            if len(picked) == config["pilot_structures"]:
                break
        if len(picked) < config["pilot_structures"]:
            picked += [r["structure_id"] for r in ordered if r["structure_id"] not in picked][
                : config["pilot_structures"] - len(picked)
            ]
        records = [r for r in records if r["structure_id"] in picked]
    validation = benchmark.validation_records() if config["mode"] == "seed" else None
    return records, validation, oracle.state_dict()


def run_training(settings):
    """Wire the frozen benchmark into reusable package training functions."""
    settings = resolve_config(settings)
    output = Path(settings["output"])
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is nonempty; choose a new run directory: {output}")
    torch.set_num_threads(settings["threads"])
    records, validation, oracle_state = select_records(Benchmark(settings["data_root"]), settings)
    config = ModelConfig(**settings["model"])
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.yaml").write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
    report = {
        "mode": settings["mode"],
        "config": settings,
        "training_records": len(records),
        "validation_records": len(validation or []),
        "oracle_state": oracle_state,
        "members": [],
        "versions": {
            "python": sys.version,
            "torch": str(torch.__version__),
            "nequip": nequip.__version__,
        },
        "cuda_available": torch.cuda.is_available(),
    }
    models = []
    started = time.perf_counter()
    for index, seed in enumerate(settings["member_seeds"]):

        def progress(row, member=index):
            if row["epoch"] % 10 == 0:
                validation_text = (
                    f" val_loss={row['validation']['loss']:.6g}" if "validation" in row else ""
                )
                print(
                    f"member={member} epoch={row['epoch']} "
                    f"train_loss={row['training']['loss']:.6g}{validation_text}",
                    flush=True,
                )

        model, metadata = train_member(
            records, config, validation, seed=seed, progress=progress, **settings["training"]
        )
        save_member(model, output / f"member_{index}.pt", metadata)
        models.append(model)
        report["members"].append(metadata)
        report["elapsed_seconds"] = time.perf_counter() - started
        (output / "training_report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
    (output / "ensemble.json").write_text(
        json.dumps(
            {
                "format": "mfip-ensemble-v1",
                "fidelities": list(FIDELITIES),
                "members": [f"member_{i}.pt" for i in range(len(models))],
                "seeds": settings["member_seeds"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    unique = list({r["structure_id"]: r for r in records}.values())
    predictions = Ensemble(models).predict(unique[:8])
    np.savez_compressed(output / "example_predictions.npz", **predictions)
    report["prediction_shapes"] = {
        k: list(v.shape) for k, v in predictions.items() if isinstance(v, np.ndarray)
    }
    report["parameter_count_per_member"] = sum(p.numel() for p in models[0].parameters())
    report["elapsed_seconds"] = time.perf_counter() - started
    (output / "training_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved ensemble and report to {output} ({report['elapsed_seconds']:.1f}s)", flush=True)
    return report
