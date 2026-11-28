"""Bare round-based active-learning loop with injectable workflow functions."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from ..contracts import Geometry, LabelProvider, Predictor, Query, TrainingRecord
from ..models import ModelConfig
from ..training import train_ensemble
from ..training.config import TrainingConfig
from ..training.evaluation import evaluate_ensemble
from .acquisition import AcquisitionScore, score_uncertainty, select_top_k


AcquisitionFunction = Callable[
    [Predictor, Sequence[Geometry], Sequence[Query]],
    Sequence[AcquisitionScore],
]
SelectionFunction = Callable[
    [Sequence[AcquisitionScore], int],
    Sequence[AcquisitionScore],
]
TrainingFunction = Callable[..., tuple[Predictor, list[dict]]]
EvaluationFunction = Callable[..., dict]


@dataclass(frozen=True)
class ActiveLearningConfig:
    policy: str = "r2scan_uncertainty"
    acquisition_seed: int = 6786
    ensemble_seeds: tuple[int, ...] = (6786, 6787, 6788)
    batch_size: int = 25
    rounds: int = 4
    prediction_batch_size: int = 8

    def __post_init__(self):
        if self.policy not in ("random", "r2scan_uncertainty"):
            raise ValueError("policy must be random or r2scan_uncertainty")
        if type(self.acquisition_seed) is not int:
            raise ValueError("acquisition_seed must be an integer")
        if len(set(self.ensemble_seeds)) < 2:
            raise ValueError("ensemble_seeds needs at least two distinct seeds")
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if type(self.rounds) is not int or self.rounds < 1:
            raise ValueError("rounds must be positive")
        if type(self.prediction_batch_size) is not int or self.prediction_batch_size < 1:
            raise ValueError("prediction_batch_size must be positive")


def random_acquisition(
    rng: np.random.RandomState,
) -> AcquisitionFunction:
    """Create a random configuration/fidelity acquisition baseline."""
    def acquire(
        ensemble: Predictor,
        geometries: Sequence[Geometry],
        eligible_queries: Sequence[Query],
    ) -> list[AcquisitionScore]:
        eligible = list(dict.fromkeys(eligible_queries))
        rng.shuffle(eligible)
        return [AcquisitionScore(sid, fidelity, 1.0) for sid, fidelity in eligible]

    return acquire


def run_active_learning(
    oracle: LabelProvider,
    validation_records,
    model_config: ModelConfig,
    training_config: TrainingConfig,
    config: ActiveLearningConfig,
    *,
    acquisition: AcquisitionFunction | None = None,
    selection: SelectionFunction | None = None,
    trainer: TrainingFunction = train_ensemble,
    evaluator: EvaluationFunction = evaluate_ensemble,
    output=None,
):
    """Repeat train, acquire, reveal, retrain, and persist active-learning rounds.

    The default policy is r²SCAN ensemble uncertainty with top-k selection.
    Pass ``acquisition`` and ``selection`` to swap in a custom cost-aware or
    multi-fidelity policy without changing the round, oracle, or retraining logic.
    """
    output = Path(output).resolve() if output is not None else None
    if output is not None:
        output.mkdir(parents=True, exist_ok=False)

    geometries = oracle.geometries()
    training_options = training_config.to_kwargs()
    rounds = []

    if acquisition is None:
        if config.policy == "random":
            acquisition = random_acquisition(np.random.RandomState(config.acquisition_seed))
        else:
            def acquisition(
                ensemble: Predictor,
                geometries: Sequence[Geometry],
                eligible_queries: Sequence[Query],
            ) -> list[AcquisitionScore]:
                return score_uncertainty(
                    ensemble,
                    geometries,
                    eligible_queries,
                    fidelity="r2scan",
                    quantity="energy",
                    batch_size=config.prediction_batch_size,
                )

    if selection is None:
        if config.policy == "random":
            selection = lambda scores, k: list(scores)[:k]
        else:
            selection = lambda scores, k: select_top_k(scores, k)

    ensemble = None
    member_metadata = None

    for round_index in range(config.rounds + 1):
        print(f"[round {round_index}/{config.rounds}] starting", flush=True)
        records: list[TrainingRecord] = oracle.training_records()

        def training_progress(member_index, row):
            if row["epoch"] % 5 == 0:
                print(
                    f"[round {round_index}] member {member_index} epoch {row['epoch']} "
                    f"train_loss={row['training']['loss']:.6g} "
                    f"validation_loss={row['validation']['loss']:.6g}",
                    flush=True,
                )

        ensemble, member_metadata = trainer(
            records,
            model_config,
            validation_records,
            seeds=config.ensemble_seeds,
            progress=training_progress,
            **training_options,
        )
        validation_metrics = evaluator(
            ensemble,
            validation_records,
            batch_size=config.prediction_batch_size,
        )
        oracle_state = oracle.state_dict()
        report_row = {
            "round": round_index,
            "cumulative_cost": oracle_state["cumulative_cost"],
            "revealed_label_count": oracle.revealed_label_count,
            "training_record_count": len(records),
            "validation_metrics": validation_metrics,
            "selected_queries": [],
        }

        print(
            f"[round {round_index}] training complete; records={len(records)} "
            f"cost={oracle_state['cumulative_cost']:.6g} "
            f"validation={validation_metrics}",
            flush=True,
        )

        if round_index == config.rounds:
            rounds.append(report_row)
            break

        eligible = oracle.eligible_queries()
        if not eligible:
            print(f"[round {round_index}] eligible pool exhausted", flush=True)
            rounds.append(report_row)
            break

        scores = acquisition(ensemble, geometries, eligible)
        print(f"[round {round_index}] scored {len(scores)} eligible actions", flush=True)
        selected = list(selection(scores, config.batch_size))
        if not selected:
            rounds.append(report_row)
            break

        oracle_state = oracle.state_dict()
        budget = oracle_state.get("budget")
        remaining_budget = None if budget is None else budget - oracle_state["cumulative_cost"]
        if remaining_budget is not None:
            affordable = []
            seen_queries = set()
            for item in selected:
                query = item.query
                if query in seen_queries:
                    continue
                cost = oracle_state["costs"][item.fidelity]
                if cost <= remaining_budget:
                    affordable.append(item)
                    seen_queries.add(query)
                    remaining_budget -= cost
            selected = affordable
        if not selected:
            rounds.append(report_row)
            break

        queries = [item.query for item in selected]
        oracle.query_batch(queries)
        print(
            f"[round {round_index}] revealed {len(queries)} labels; "
            f"cost={oracle.state_dict()['cumulative_cost']:.6g}",
            flush=True,
        )
        report_row["selected_queries"] = [
            {"structure_id": item.structure_id, "fidelity": item.fidelity, "score": item.score}
            for item in selected
        ]
        rounds.append(report_row)

        if output is not None:
            (output / "progress.json").write_text(
                json.dumps({"rounds": rounds}, indent=2) + "\n"
            )

    report = {
        "config": asdict(config),
        "rounds": rounds,
        "final_cumulative_cost": oracle.state_dict()["cumulative_cost"],
    }

    if output is not None:
        if ensemble is None or member_metadata is None:
            raise RuntimeError("No ensemble was trained")
        ensemble.save(output / "checkpoints", member_metadata)
        (output / "active_learning_report.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        (output / "oracle_state.json").write_text(
            json.dumps(oracle.state_dict(), indent=2) + "\n"
        )
        print(f"[complete] report={output / 'active_learning_report.json'}", flush=True)
        print(f"[complete] oracle_state={output / 'oracle_state.json'}", flush=True)
    return report
