"""Run matched retrospective active-learning experiments and baselines."""

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from mfip import ModelConfig, TrainingConfig
from mfip.active_learning import ActiveLearningConfig, run_active_learning
from training_data import Benchmark


def single_run(args, settings, benchmark, policy, acquisition_seed, r2scan_cost, output):
    if r2scan_cost <= 0:
        raise ValueError("r2SCAN cost must be positive")

    oracle = benchmark.make_oracle(
        run_id=args.run_id,
        r2scan_cost=r2scan_cost,
        budget=args.budget,
        initialize_seed=True,
    )
    model_config = ModelConfig(**settings["model"])
    training_config = TrainingConfig(**settings["training"])
    active_config = ActiveLearningConfig(
        policy=policy,
        acquisition_seed=acquisition_seed,
        ensemble_seeds=tuple(settings.get("member_seeds", (6786, 6787, 6788))),
        batch_size=args.batch_size,
        rounds=args.rounds,
        prediction_batch_size=settings["training"].get("batch_size", 8),
    )
    report = run_active_learning(
        oracle,
        benchmark.validation_records(),
        model_config,
        training_config,
        active_config,
        output=output,
    )
    summary = {
        "run_id": args.run_id,
        "policy": policy,
        "acquisition_seed": acquisition_seed,
        "r2scan_cost": r2scan_cost,
        "budget": args.budget,
        "batch_size": args.batch_size,
        "rounds": args.rounds,
        "output": str(output.resolve()),
        "final_cumulative_cost": report["final_cumulative_cost"],
    }
    (output / "experiment_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "seed_training_gpu.yaml"))
    parser.add_argument("--run-id", default="run_0", choices=("run_0", "run_1", "run_2"))
    parser.add_argument("--policy", choices=("r2scan_uncertainty", "random"), action="append")
    parser.add_argument("--acquisition-seed", type=int, action="append")
    parser.add_argument("--r2scan-cost", type=float, action="append")
    parser.add_argument("--budget", type=float, default=2000.0)
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--matrix", action="store_true", help="Run the full policy/cost/acquisition-seed matrix")
    args = parser.parse_args()

    if args.budget < 0:
        parser.error("--budget must be nonnegative")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.rounds < 1:
        parser.error("--rounds must be positive")

    settings = yaml.safe_load(Path(args.config).read_text())
    if args.epochs is not None:
        settings["training"]["epochs"] = args.epochs
    if args.device is not None:
        settings["training"]["device"] = args.device

    policies = args.policy or ["r2scan_uncertainty", "random"]
    acquisition_seeds = args.acquisition_seed or [6786, 6787, 6788]
    r2scan_costs = args.r2scan_cost or [2.0, 5.0, 10.0]
    benchmark = Benchmark(ROOT)

    matrix_output = args.output.resolve()
    summaries = []
    if args.matrix:
        matrix_output.mkdir(parents=True, exist_ok=True)
        for policy in policies:
            for r2scan_cost in r2scan_costs:
                for acquisition_seed in acquisition_seeds:
                    name = f"{policy}_run-{args.run_id}_cost-{r2scan_cost:g}_seed-{acquisition_seed}"
                    output = matrix_output / name
                    if output.exists():
                        print(f"Skipping existing experiment: {output}", flush=True)
                        summaries.append({
                            "run_id": args.run_id,
                            "policy": policy,
                            "acquisition_seed": acquisition_seed,
                            "r2scan_cost": r2scan_cost,
                            "budget": args.budget,
                            "batch_size": args.batch_size,
                            "rounds": args.rounds,
                            "output": str(output.resolve()),
                            "skipped_existing": True,
                        })
                        continue
                    print(
                        f"[matrix] starting policy={policy} cost={r2scan_cost:g} "
                        f"seed={acquisition_seed} output={output}",
                        flush=True,
                    )
                    summary = single_run(
                        args, settings, benchmark, policy, acquisition_seed,
                        r2scan_cost, output,
                    )
                    summaries.append(summary)
                    print(json.dumps(summary, sort_keys=True), flush=True)

        matrix_output.joinpath("experiment_matrix.json").write_text(
            json.dumps({"experiments": summaries}, indent=2) + "\n"
        )
    else:
        # Default single-run behavior
        policy = policies[0]
        r2scan_cost = r2scan_costs[0]
        acquisition_seed = acquisition_seeds[0]
        name = f"{policy}_run-{args.run_id}_cost-{r2scan_cost:g}_seed-{acquisition_seed}"
        output = args.output.resolve()
        summary = single_run(
            args, settings, benchmark, policy, acquisition_seed,
            r2scan_cost, output,
        )
        print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
