"""Run one formal experiment. --list and --check never start training."""
import argparse
import importlib.util
from collections import Counter
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys

TRAINING_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TRAINING_ROOT))

from data.interface import Benchmark
from mfip import ModelConfig
from mfip.data.neighbors import NeighborCache
from mfip.active_learning import run_active_learning


def main(argv=None):
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument('--config', type=Path,
                               default=TRAINING_ROOT / 'configs/active_learning.py',
                               help='Experiment configuration Python file')
    config_args, _ = config_parser.parse_known_args(argv)
    config_path = config_args.config.resolve()
    spec = importlib.util.spec_from_file_location('_mfip_experiment_settings', config_path)
    if spec is None or spec.loader is None:
        raise ValueError(f'Cannot load experiment configuration: {config_path}')
    settings = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = settings
    spec.loader.exec_module(settings)
    parser = argparse.ArgumentParser(description=__doc__, parents=[config_parser])
    tasks = [(suite, name) for suite in settings.schedules for name in settings.experiments]
    parser.add_argument("--suite", choices=list(settings.schedules),
                        help="Acquisition schedule; defaults to the first configured schedule")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--experiment", choices=list(settings.experiments))
    selection.add_argument("--index", type=int, choices=range(len(settings.experiments)))
    selection.add_argument("--task-index", type=int, choices=range(len(tasks)),
                           help="Experiment task index across both schedules")
    parser.add_argument("--list", action="store_true", help="List all tasks, or filter by --suite")
    parser.add_argument("--check", action="store_true", help="Print settings without loading data or training")
    parser.add_argument("--smoke", action="store_true", help="Use 2 epochs, 1 acquisition, and K=2 in a separate directory")
    args = parser.parse_args(argv)
    if args.task_index is not None and args.suite is not None:
        parser.error("--task-index already selects a suite; do not combine it with --suite")
    if args.list:
        for task_index, (suite, name) in enumerate(tasks):
            if args.suite is None or args.suite == suite:
                index = list(settings.experiments).index(name)
                print(f"{task_index:2d}  {suite:9s}  policy={index:2d}  {name}")
        return
    if args.task_index is not None:
        suite, name = tasks[args.task_index]
    else:
        if args.experiment is None and args.index is None:
            parser.error("Choose --experiment NAME, --index N, or --task-index N; use --list for all tasks")
        suite = args.suite or next(iter(settings.schedules))
        name = args.experiment if args.experiment is not None else list(settings.experiments)[args.index]
    schedule = settings.schedules[suite]
    selection_config = replace(settings.experiments[name], k=schedule.k)
    training_config = settings.training_config
    loop_config = replace(settings.loop_config, rounds=schedule.rounds)
    output_root = settings.output_root / suite
    if args.smoke:
        training_config = replace(training_config, epochs=2, log_every=1)
        selection_config = replace(selection_config, k=2)
        loop_config = replace(loop_config, rounds=1)
        output_root = settings.output_root.parent / f"smoke_{settings.run_id}" / suite
    run_dir = output_root / name
    if args.check:
        print(json.dumps({
            "configuration_file": str(config_path),
            "suite": suite, "experiment": name, "smoke": args.smoke,
            "data_root": str(settings.data_root), "dataset": settings.dataset_name,
            "run_id": settings.run_id, "run_dir": str(run_dir),
            "model": settings.model_parameters,
            "avg_num_neighbors": "computed from the initial training structures",
            "normalization": asdict(settings.normalization_config),
            "training": asdict(training_config), "inference": asdict(settings.inference_config),
            "cost_model": settings.cost_model.to_dict(),
            "selection": asdict(selection_config), "loop": asdict(loop_config),
        }, indent=2))
        return

    # Refuse existing outputs; explicit CUDA fails rather than falling back to CPU.
    if run_dir.exists():
        raise FileExistsError(f"Experiment already exists: {run_dir}")
    settings.inference_config.resolved_device()
    training_config.to_ensemble_kwargs()
    import torch
    torch.set_num_threads(1)

    benchmark = Benchmark(settings.data_root, dataset_name=settings.dataset_name)
    oracle = benchmark.make_oracle(
        run_id=settings.run_id, cost_model=settings.cost_model,
        budget=None, initialize_seed=True,
    )
    train_records = oracle.training_records()
    val_records = benchmark.validation_records()
    structures = {row["structure_id"]: row for row in train_records}
    neighbors = NeighborCache()
    n_edges = sum(len(neighbors.get(row, settings.model_parameters["cutoff"])[0])
                  for row in structures.values())
    n_atoms = sum(row["nsites"] for row in structures.values())
    model_config = ModelConfig(**settings.model_parameters, avg_num_neighbors=n_edges / n_atoms)
    print(f"Experiment: {suite}/{name} | output: {run_dir}", flush=True)
    print(f"Initial training: {len(structures)} structures | "
          f"labels: {dict(Counter(row['fidelity'] for row in train_records))} | "
          f"average neighbors: {model_config.avg_num_neighbors:.5f}", flush=True)

    report = run_active_learning(
        oracle=oracle, validation_records=val_records,
        model_config=model_config,
        normalization_config=settings.normalization_config,
        training_config=training_config, inference_config=settings.inference_config,
        selection_config=selection_config, loop_config=loop_config, run_dir=run_dir,
    )
    print(f"{name}: {report['status']} | {len(report['rounds'])} evaluated rounds", flush=True)


if __name__ == "__main__":
    main()
