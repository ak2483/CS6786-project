# Running and analyzing active learning

Edit the [annotated configuration](../configs/active_learning.py) for dataset, initial seed, model, normalization,
training, inference, costs, selection and schedules. Paths resolve relative to
this checkout.
A new experiment needs a fresh output directory: existing results are never
silently overwritten or resumed.

## Train an initial ensemble

Run commands from the repository root after installing the package. To train an
ensemble on the configured initial labels without active-learning rounds:

```bash
python scripts/training/train_ensemble.py --output outputs/initial_ensemble
```

This uses `configs/active_learning.py`; pass `--config PATH` to use another
configuration. For a small CPU check with two members and two epochs:

```bash
python scripts/training/train_ensemble.py --pilot --output outputs/initial_pilot
```

## Run active learning

The configured benchmark compares 11 acquisition/batch strategies under two
schedules: K=100 for 10 acquisitions and K=200 for 5 acquisitions (22 experiments).
Each acquires 1,000 new structure-fidelity labels. Random uses PBE, r²SCAN, or a
random eligible fidelity. PV and CFVR each use energy or forces, with independent
or weighted LCMD selection. Training starts fresh each round and includes the
final fit after the last acquisition. Weighted LCMD defaults to batch-only
centers: the highest-score query starts the batch, and subsequent queries add
centers within that batch. To compare against historical training centers, set
`lcmd_center_mode="training_and_batch"` inside `selection_defaults` in the configuration.

From the repository root, these are three uses of the same entry script:

```bash
# List the configured experiments; does not train.
python scripts/training/run_active_learning.py --list

# Inspect one experiment's resolved settings; does not train.
python scripts/training/run_active_learning.py --suite k100_r10 --experiment cfvr_forces_lcmd --check

# Start that experiment on the device selected in the configuration.
python scripts/training/run_active_learning.py --suite k100_r10 --experiment cfvr_forces_lcmd
```

`--check` prints settings without starting training. `--smoke` runs two epochs,
one acquisition and K=2 in a separate output directory, with the configured
full initial dataset/model/device. For a much smaller CPU model use the
`train_ensemble.py --pilot` example instead.

## Outputs and round ordering

```text
outputs/active_learning/huber_matched/<schedule>/<strategy>/
  config.json
  metrics.csv
  round_0/
    member_0/  # best.pt, last.pt, metrics.csv
    member_1/
    member_2/
    ensemble.json
    selected_queries.csv
    state.json
    predictions/  # only caches required by that strategy
  round_1/
  ...
```

Round 0 fits the initial labels. Its selected queries are added to the training
set for round 1. R acquisitions therefore produce R+1 fits. Each batch contains
K distinct structures, with one queried fidelity for each; a structure may
receive its other fidelity in another round. Equal query counts do not imply
equal final unique-structure counts or costs.

`metrics.csv` contains validation metrics of the ensemble mean and the cost of
the labels actually used for that fit, including initial labels. Costs are
arbitrary units. `state.json` records the fit's training query list and oracle
state, which can also include the just-acquired next batch.

## Evaluate without retraining

```bash
python scripts/training/evaluate.py \
  --run outputs/active_learning/huber_matched/k100_r10/random_pbe \
  --all-rounds --split test --device cuda \
  --output outputs/evaluation/k100_random_pbe_test.csv
python scripts/training/plot_active_learning.py \
  outputs/active_learning/huber_matched/k100_r10/random_pbe \
  outputs/active_learning/huber_matched/k100_r10/random_r2scan \
  --output outputs/figures/random_validation.png
```

Omit `--all-rounds` to evaluate one standalone ensemble or one `round_N`
directory. The CSV includes ensemble-mean and individual-member MAEs/RMSEs.
Energy is per atom; force error averages Cartesian components. Member standard
deviation describes model variation within one experiment, not uncertainty
across independent active-learning repeats. Do not tune methods on test results.

Tutorial 03 reads saved CSVs and draws comparisons without running models.
Compare schedules separately and clearly identify split, fidelity, metric and
whether a point is a member or ensemble mean. Single-run curves do not establish
statistical superiority; paired experiment repeats are needed for that claim.

## Previous entry points

The former YAML configs and member-array scripts are replaced by the shared
Python config and current package ensemble trainer. Use `train_ensemble.py`
for initial ensemble training. Legacy reports are not silently interpreted
as the new output format. The previous source remains at the commit documented
in the [development notes](workflows.md#development-and-checks).
