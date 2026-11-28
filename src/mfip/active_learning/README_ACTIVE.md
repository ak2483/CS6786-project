# Active-learning integration

`loop.py` runs a repeated active-learning experiment:

1. Train an ensemble on the labels currently revealed by the oracle.
2. Call an acquisition function on the eligible structure-fidelity pairs.
3. Call a selection function to form the next batch.
4. Reveal the selected labels through the oracle.
5. Evaluate validation metrics and repeat.

## Basic usage

```python
from mfip.active_learning import ActiveLearningConfig, run_active_learning

config = ActiveLearningConfig(
    policy="r2scan_uncertainty",
    acquisition_seed=6786,
    ensemble_seeds=(6786, 6787, 6788),
    batch_size=25,
    rounds=4,
)

report = run_active_learning(
    oracle,
    benchmark.validation_records(),
    model_config,
    training_config,
    config,
    output="outputs/active_learning_run0",
)
```

The default acquisition function calls `score_uncertainty` at r²SCAN using
per-atom energy variance. The default selection function calls `select_top_k`.
The oracle remains responsible for revealing labels and rejecting invalid or
over-budget queries.

## Replace acquisition or selection

Acquisition and selection are ordinary callables, so they can be replaced
independently:

```python
def acquisition(ensemble, geometries, eligible_queries):
    return my_acquisition_scores(
        ensemble,
        geometries,
        eligible_queries,
    )


def selection(scores, k):
    return my_cost_or_diversity_selector(scores, k)


report = run_active_learning(
    oracle,
    benchmark.validation_records(),
    model_config,
    training_config,
    config,
    acquisition=acquisition,
    selection=selection,
    output="outputs/custom_active_learning",
)
```

Acquisition must return objects with `structure_id`, `fidelity`, and `score`.
Selection must return objects accepted by `LabelOracle.query_batch`; each item
must expose `.query` as `(structure_id, fidelity)`. `AcquisitionScore` already
provides this interface.

The loop passes every oracle-eligible action to the acquisition callable. It does
not filter by fidelity or apply cost rules. A custom acquisition function can
rank PBE and r²SCAN actions, incorporate costs or cross-fidelity covariance, or
implement Gaussian conditioning. A custom selection function can enforce budgets,
prefer diverse structures, or batch candidate-fidelity pairs.

## Replace training or evaluation

The loop also accepts optional trainer and evaluator callables:

```python
report = run_active_learning(
    oracle,
    benchmark.validation_records(),
    model_config,
    training_config,
    config,
    trainer=my_trainer,
    evaluator=my_evaluator,
)
```

`trainer` must return `(ensemble, member_metadata)` and accept the revealed
records, validation records, ensemble seeds, and training options in the same
way as `train_ensemble`. `evaluator` must accept
`(ensemble, records, batch_size=...)`.

This integration boundary allows a future pretrained or Gaussian-process model to
be added without changing the repeated-round, oracle, persistence, or reporting
flow.

## Baselines

Set `policy="random"` for a matched random configuration/fidelity baseline or
`policy="r2scan_uncertainty"` for the existing ensemble uncertainty baseline.
When constructed through the same configuration, both use the same oracle, seed,
validation set, ensemble seeds, batch size, and retraining settings.

## Outputs

With `output` supplied, the loop writes:

- `progress.json`: metrics and selected queries after each completed round
- `oracle_state.json`: cumulative cost and reveal ledger
- `checkpoints/`: final ensemble checkpoint manifest and members
- `active_learning_report.json`: final summary and full round history

Validation and test records are not passed to acquisition. Normal benchmark use
keeps held-out labels in the separate validation and test interfaces.

## Matched experiment matrix

`run_active_learning.py` runs the proposal baselines with matched settings:

```bash
.venv/bin/python scripts/training/run_active_learning.py \
  --matrix \
  --run-id run_0 \
  --policy r2scan_uncertainty --policy random \
  --acquisition-seed 6786 --acquisition-seed 6787 --acquisition-seed 6788 \
  --r2scan-cost 2 --r2scan-cost 5 --r2scan-cost 10 \
  --budget 2000 --batch-size 25 --rounds 4 \
  --epochs 500 --device cuda \
  --output outputs/active_learning_matrix
```

The command creates one directory per policy/cost/acquisition-seed combination
and writes `experiment_matrix.json` with final costs and output locations.
Existing nonempty experiment directories are skipped, preventing accidental
overwrite or duplicate label reveals.

Use the following one-epoch CPU commands for control-flow smoke runs. The
uncertainty and random runs use separate output directories; smoke results are
not evidence for the proposal's scientific comparison.

```bash
.venv/bin/python scripts/training/run_active_learning.py --config configs/pilot.yaml --policy r2scan_uncertainty --acquisition-seed 6786 --r2scan-cost 2 --budget 602 --batch-size 1 --rounds 1 --epochs 1 --device cpu --output outputs/active_learning_smoke_uncertainty
.venv/bin/python scripts/training/run_active_learning.py --config configs/pilot.yaml --policy random --acquisition-seed 6786 --r2scan-cost 2 --budget 602 --batch-size 1 --rounds 1 --epochs 1 --device cpu --output outputs/active_learning_smoke_try1
```

## Learning-curve summary and plots

After experiments finish:

```bash
.venv/bin/python scripts/training/plot_active_learning.py \
  --input outputs/active_learning_matrix \
  --output outputs/active_learning_plots
```

This reads every `active_learning_report.json`, aggregates validation MAE by
policy, r²SCAN cost, and round, and writes:

- `learning_curve_summary.json`: per-run rows and policy aggregates
- `learning_curves_cost-*.png`: mean r²SCAN energy and force MAE versus cost

With at least three acquisition seeds, the plot's shading represents variability
across runs. Repeated runs should keep the run ID, initial labels, model seeds,
training settings, batch size, and seed cost identical within a comparison.
