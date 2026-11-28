# Running and analyzing active learning

Edit `configs/active_learning.py` for dataset, initial seed, model, normalization,
training, inference, costs, selection and schedules. Paths resolve relative to
this checkout; no Expanse home directory is embedded in the Python entry points.
A new experiment needs a fresh output directory: existing results are never
silently overwritten or resumed.

## Train locally or in a GPU allocation

From the repository root:

```bash
python scripts/training/run_active_learning.py --list
python scripts/training/run_active_learning.py --suite k100_r10 --experiment cfvr_forces_lcmd --check
python scripts/training/run_active_learning.py --suite k100_r10 --experiment cfvr_forces_lcmd
```

`--check` prints settings without starting training. `--smoke` runs two epochs,
one acquisition and K=2 in a separate output directory, with the configured
full initial dataset/model/device. For a much smaller CPU model use the
`train_ensemble.py --pilot` example instead.

## Slurm on Expanse

Activate your Python environment and submit from the repository root. Create
the log directory before submission because Slurm opens log files before the
script starts. Supply your allocation name; it is deliberately not hard-coded.

```bash
mkdir -p logs
export MFIP_PYTHON="$(command -v python)"
sbatch --account=YOUR_ALLOCATION scripts/slurm/active_learning.sbatch
```

The example uses one GPU, four CPUs and 32 GB per task, a 12-hour limit, and
array indices 0–21 with at most four tasks running concurrently. Adjust resource
limits/concurrency to your allocation. The three ensemble members share the
task's GPU. Submission itself is never performed by the tutorials. Set any
site-specific filesystem constraint required for your storage at submission.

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
Python config and current package ensemble trainer. `train_model.py` is now a
small alias of `train_ensemble.py`. Legacy reports are not silently interpreted
as the new output format. The previous source remains at the commit documented
in the [project README](../README.md#development-and-checks).
