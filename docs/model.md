# MFIP

Multi-fidelity interatomic potentials and active learning for MatPES binary oxides.
MFIP uses a shared NequIP backbone, separate PBE and r²SCAN energy heads, and
forces obtained by differentiating energy with respect to atomic positions.
Independent ensemble members provide uncertainty estimates for selecting new
structure–fidelity labels.

This guide describes the reusable package copied into the course repository.
The repository also contains data adapters, experiment notebooks and launchers;
see the [project README](../README.md) for those entry points.

## Installation

The current package requires **Python 3.13**. From the repository root:

```bash
python -m pip install -e '.[nequip]'
```

The training backend pins `nequip==0.19.1`. The distribution name is
`cs6786-mfip`; the Python import is `mfip`. Install PyTorch appropriate for your
machine before GPU training. `pip install -e .` installs only the base package,
without the optional NequIP training backend. No dataset is downloaded.

## Configuration

| Configuration | Controls |
|---|---|
| `ModelConfig` | Atom types, cutoff, NequIP backbone, average neighbor count |
| `TrainingConfig` | Loss, optimizer settings, EMA, stopping, ensemble execution |
| `NormalizationConfig` | Energy references and output scales per fidelity |
| `InferenceConfig` | Prediction/embedding batch sizes and device |
| `SelectionConfig` | Acquisition method, output quantity, K, batch method, seeds |
| `ActiveLearningConfig` | Number of acquisition rounds |
| `CostModel` | Query costs shared by selection and oracle accounting |

Current training settings use Huber loss, learning rate 0.01, batch size 5,
energy:force weights 1:5, global L2 gradient clipping at 1.0, and a maximum of
100 epochs with early stopping. See the **[parameter reference](configuration.md)**
for every field, units, and the meanings of checkpoint and scheduler settings.

## Data interface

MFIP accepts dictionaries supplied by a dataset adapter. One training record
represents one `(structure_id, fidelity)` label:

- Geometry: `structure_id`, `nsites`, `atomic_numbers`, `positions`, `cell`, `pbc`.
- Fidelity: `"pbe"` or `"r2scan"`.
- Observed labels: total `energy` in eV and `forces` of shape `[N, 3]` in eV/Å.

Positions and cell vectors are in Å. Missing labels are masked. Normalization
places additional requirements on available labels. Candidate geometries must
not expose hidden labels to the selection policy. See [data and workflow contracts](workflows.md).

## Train an ensemble

The following function accepts training records, disjoint validation records,
and a model configuration from your dataset adapter. Supply the element list and
compute `avg_num_neighbors` from training structures at the selected cutoff.

```python
from mfip import TrainingConfig, train_ensemble
from mfip.data import NormalizationConfig, fit_normalization


def fit_ensemble(records, validation, model_config, run_dir):
    training = TrainingConfig(
        device="cuda", member_seeds=(6786, 2473, 9105),
        parallel=True, log_every=10,
    )
    norm = fit_normalization(
        records, model_config, **NormalizationConfig().to_kwargs()
    )
    return train_ensemble(
        records, model_config, validation_records=validation,
        normalization=norm, run_dir=run_dir,
        **training.to_ensemble_kwargs(),
    )
```

Use a fresh output directory. Parallel training runs one independent process
per member on the **same CUDA GPU**. Call this function under
`if __name__ == "__main__":` in a standalone script. For CPU execution, use
`device="cpu", parallel=False`.

For one member, use `train_member(..., **training.to_member_kwargs())`.
Use `to_ensemble_kwargs()` for ensemble training; `to_kwargs()` contains only
common training options and omits member seeds, parallelism, and logging.

## Reload and predict

AL rounds and parallel-training runs contain an `ensemble.json` manifest:

```python
from mfip import Ensemble


def predict_saved_ensemble(run_dir, geometries):
    ensemble = Ensemble.load(run_dir, device="cuda")
    return ensemble.predict(geometries, batch_size=8, compute_forces=True)
```

For standalone sequential training without a manifest, pass a list of
`member_*/best.pt` paths to `Ensemble.load`. Predictions contain individual
members and ensemble moments in physical units. Ensemble-mean prediction MAE
and the mean of individual members' MAEs are different quantities.

## Run active learning

An external oracle owns the label store and query ledger. Initialize its seed
labels and configure its `cost_model` before calling the loop. The fixed-K loop
requires `budget=None`. This function takes the initialized oracle as input:

```python
from mfip import InferenceConfig, TrainingConfig
from mfip.data import NormalizationConfig
from mfip.active_learning import (
    ActiveLearningConfig, SelectionConfig, run_active_learning,
)


def run_experiment(oracle, validation, model_config, run_dir):
    return run_active_learning(
        oracle=oracle, validation_records=validation,
        model_config=model_config,
        normalization_config=NormalizationConfig(),
        training_config=TrainingConfig(
            device="cuda", parallel=True,
            member_seeds=(6786, 2473, 9105), log_every=10,
        ),
        inference_config=InferenceConfig(device="cuda"),
        selection_config=SelectionConfig(
            method="cross_fidelity_variance_reduction",
            target_quantity="forces", batch_method="weighted_lcmd",
            lcmd_center_mode="batch_only",
            weight_clusters=True, weight_points=True, k=100, seed=6786,
        ),
        loop_config=ActiveLearningConfig(rounds=10),
        run_dir=run_dir,
    )
```

Each round trains from scratch on all revealed labels, evaluates the best
checkpoints, and selects K distinct eligible structures with one fidelity each.
A later round may query another fidelity of a previously seen structure.
The final acquisition is followed by another fit: 10 acquisitions require
11 ensemble fits. Label count and unique structure count are different.
If fewer than K eligible structures remain, the loop stops without a partial batch.

Normalization is recomputed from revealed training records each round. The
model configuration, including the supplied average neighbor count, stays fixed.
Validation labels do not enter training, normalization, or acquisition.

## Acquisition and batch selection

| Method | Behavior |
|---|---|
| `random` | Uniform structure sampling, then an eligible fidelity; optionally restrict to PBE or r²SCAN |
| `predictive_variance` (PV) | Selected output's ensemble variance divided by query cost |
| `cross_fidelity_variance_reduction` (CFVR) | Componentwise proxy for HF variance reduction, divided by query cost |

PV and CFVR support `target_quantity="energy"` or `"forces"`, and
`batch_method="independent"` or `"weighted_lcmd"`. Energy uses per-atom energy
variance; force contributions are averaged over 3N components. These acquisition
channels are separate from the training energy/force loss weights.

Random sampling requires `batch_method="independent"`. Its `random_fidelity`
can be `"pbe"`, `"r2scan"`, or `"random"`. Costs are recorded but do not affect
random sampling probabilities.

LCMD uses mean-pooled scalar backbone features concatenated across ensemble
members and divided by sqrt(M). By default, centers contain only structures
selected in the current batch (`lcmd_center_mode="batch_only"`): start at the
highest acquisition score, then add each selected structure as a center.
Historical LF labels therefore do not automatically suppress HF upgrades.
Use `"training_and_batch"` to also initialize centers from training structures.
Distances determine nearest-center clusters;
the two weighting switches multiply squared distance by acquisition score in
cluster sums and within-cluster selection. Scores already contain cost; do not
divide by cost again. Disabling both weights gives geometric LCMD, not random sampling.

CFVR is a componentwise local proxy, not exact joint information gain or a
prediction of retraining benefit. The force extension can depend on coordinate
orientation. See [workflow details](workflows.md).

## Saved results

```text
experiment/
├── config.json
├── metrics.csv
└── round_0/                  # Also round_1 ... round_N
    ├── member_0/             # metrics.csv, best.pt, last.pt
    ├── member_1/
    ├── member_2/
    ├── ensemble.json
    ├── selected_queries.csv
    ├── state.json
    └── predictions/          # Policy-dependent files
        ├── pool_variances.npz
        ├── backbone_embeddings.npz
        └── acquisition_scores.csv
```

Random selection produces no prediction scores; embeddings are saved only for
LCMD. The final fit performs no acquisition. `state.json` records the training
queries, normalization, selected queries, and oracle state. Root `metrics.csv`
summarizes validation errors and cumulative labeling cost.

Read results with `load_active_learning_report(run_dir)` from
`mfip.active_learning`. Existing experiment directories are rejected. The AL
loop does not automatically resume interrupted experiments. Individual training
checkpoints contain restart state, but this is a separate API.
Current checkpoint format is `mf-nequip-v3`; older formats require retraining.

## Development

```text
src/mfip/
├── models/                   # Shared backbone and fidelity heads
├── data/                     # Records, graphs, normalization
├── training/                 # Losses, training, EMA, checkpoints
├── active_learning/          # Costs, policies, batch selection, loop
├── resources/matpes/         # Reference tables, provenance, upstream license
├── inference.py
└── contracts.py
docs/                         # Configuration and integration reference
tests/                        # CPU tests
```

With the training backend installed, run from the repository root:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest discover -s tests -v
```

The package uses the [MIT license](../LICENSE). Bundled MatPES reference tables
retain their [upstream BSD-3-Clause license](../src/mfip/resources/matpes/LICENSE).
