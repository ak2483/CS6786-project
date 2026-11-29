# Data and workflow reference

## Records and units

The types in [`contracts.py`](../src/mfip/contracts.py) describe ordinary
dictionaries. Geometry fields are:

| Field | Shape / meaning |
|---|---|
| `structure_id` | Nonempty stable string |
| `nsites` | Number of atoms N |
| `atomic_numbers` | `[N]`, integer atomic numbers |
| `positions` | `[N, 3]`, Å |
| `cell` | `[3, 3]`, Å |
| `pbc` | `[3]`, periodic-boundary flags |

A labeled record adds `fidelity` (`pbe` or `r2scan`), `energy` (total eV), and
`forces` (`[N, 3]`, eV/Å). Energy and force labels may be absent or `None`;
masking excludes their placeholders from the loss. Each training record must
have at least one observed modality to contribute a loss. The selected
normalization method may require additional labels across the training set.

The same geometry can have one record for PBE and another for r²SCAN. Two such
records are two labels, not two distinct structures. Keep atom ordering aligned
between geometry, forces, and predictions. Use group-aware dataset splits to
keep related configurations from leaking across training and evaluation sets;
the package checks structure-ID separation in the AL loop, not parent-family separation.

## Normalization

`fit_normalization(records, model_config, **normalization_config.to_kwargs())`
uses only supplied training labels. All methods return per-fidelity, per-element
energy shifts and scales in the same format.

| Shift method | Source |
|---|---|
| `isolated_atom` | Bundled MatPES reference energies; no network lookup |
| `composition_fit` | Composition/energy fit with per-atom or total-energy residual weighting |
| `per_atom_mean` | Mean E/N across structures; one shared shift for all types within each fidelity |
| `provided` | User mapping `{fidelity: {element_symbol: energy_in_eV}}` |

`composition_fit` retains a 1e-8 ridge penalty. Rank-deficient compositions do
not uniquely determine atomic energies. Missing required fitting species or
reference values raise errors instead of silently substituting zeros.

`scale_method="per_type_forces_rms"` computes force-component RMS separately
for every element and fidelity. `"forces_rms"` computes one shared scale per
fidelity. These are energy-output scales in the model; forces follow from
energy differentiation, without a separate force shift or force-output scale.
Changing energy shifts does not change the force-derived scale statistic.

Active fidelities need force labels with positive RMS for the requested scales.
Entirely unobserved heads are marked inactive and use unit scales. MatPES
isolated-atom references require compatible, unshifted DFT total energies;
do not apply them blindly to formation energies or previously shifted labels.
Reference provenance and numerical normalization are stored in checkpoints.

## Oracle interface for the AL loop

Provide an adapter with these methods and attributes:

| API | Responsibility |
|---|---|
| `geometries()` | Unique candidate geometries, with stable IDs |
| `eligible_queries()` | Unqueried `(structure_id, fidelity)` pairs |
| `training_records()` | All labels revealed so far, including initial labels |
| `query_batch(queries)` | Reveal selected labels and update the ledger and cost |
| `state_dict()` | Serializable state, including `budget` and `cumulative_cost` |
| `cost_model` | Callable `(geometry, fidelity) -> cost`, with `to_dict()` |

`budget` must be absent or `None`. Use the same cost model for scoring and
accounting. The loop reads `context.run_id` when supplied in the oracle state.
`restore_state()` is part of the general provider protocol but is not called
automatically by the current loop.

In a retrospective benchmark, the oracle can hold precomputed labels while
keeping them hidden from the predictor and selector. In a deployment adapter,
`query_batch` could obtain new calculations instead. DFT job submission and
candidate generation are outside this package's current loop implementation.

## Training, checkpoint selection, and evaluation

Each AL round trains fresh members on all currently revealed labels. No previous
weights or optimizer state are passed. Normalization is recomputed from those
labels; the supplied model configuration is held fixed. Ensemble members share
the training records and differ in initialization and shuffle seed.

EMA weights are used for validation and best checkpoint selection when EMA is
enabled. The optimizer trains raw weights. `best.pt` stores the selected model;
`last.pt` includes restart state. A standalone training resume requires an
explicit checkpoint and a fresh run directory. The AL loop itself does not
resume interrupted rounds.

The current `weighted_mae` monitor averages available **total-energy MAE in eV**
and **force-component MAE in eV/Å**, across fidelities. It is not a dimensionless
metric, an HF-only metric, or the 1:5 training objective. Energy-per-atom and
per-fidelity force MAEs are reported separately. Select the same checkpoint
when comparing its different metrics.

For direct evaluation of already prepared batches:

```python
from mfip.training import evaluate


def evaluate_batches(model, batches, training):
    return evaluate(
        model, batches,
        energy_weight=training.energy_weight,
        force_weight=training.force_weight,
        loss_type=training.loss_type,  # evaluate() defaults to "mse" if omitted.
        huber_delta_energy=training.huber_delta_energy,
        huber_delta_force=training.huber_delta_force,
    )
```

`evaluate_ensemble` in `mfip.training` reports metrics of the ensemble mean
prediction. The course `scripts/training/evaluate.py` also evaluates individual
members. A mean and standard deviation across member MAEs
describe member variation, not variation across independent AL experiments.

## Acquisition and costs

`predict_variances` computes the moments used by `score_predictive_variance`
and `score_cross_fidelity_variance_reduction`. They return acquisition rows
that include utility and cost. Choose either per-atom energy or force components;
the training E/F weights do not enter acquisition.

CFVR computes covariance-squared/variance per component before averaging force
contributions. It ignores cross-component information and model retraining.
With small ensembles, correlations are noisy; the componentwise force extension
can depend on coordinate orientation. It is not exact full-vector variance reduction.

`select_top_k(..., unique_structures=True)` and `select_lcmd` select at most
one fidelity per structure within a batch. The loop requires exactly K distinct
eligible structures and rejects invalid selector results. LCMD retains the highest
scoring eligible fidelity for each structure. With the default
`SelectionConfig(lcmd_center_mode="batch_only")`, each round starts with no centers:
select the highest acquisition score first, then use only structures already
selected in this batch as centers. Historical labels still determine eligibility
and model predictions, but do not introduce zero-distance centers for HF upgrades.
The cluster and point priorities both use acquisition-weighted squared distances
by default; cost is already included in the acquisition score.

Set `lcmd_center_mode="training_and_batch"` to initialize centers from historical
training structures as well. At the low-level `select_lcmd` API, omit
`training_embeddings` (or pass `None`) for batch-only centers; pass a training
embedding table explicitly for historical centers. The latter can suppress
other-fidelity upgrades through zero distance. Each selected structure is added
as a center in either mode, and the mode is saved with the round selection trace.
Disabling both LCMD weights gives geometric selection, not random sampling.

The cost modes are:

- `uniform`: every query costs 1, irrespective of fidelity or geometry.
- `fidelity_only`: PBE and r²SCAN cost their configured multipliers.
- `structure_aware`: `rho_f * Nk**kpoint_exponent * Ne**electron_exponent * V**volume_exponent`.

Structure-aware cost uses the full reconstructed k-point mesh, neutral-cell
valence-electron count, and cell volume in Å³. It supports fully periodic
structures containing this project's 16 elements. Its units are arbitrary,
not seconds. The timing exponents are an approximation and the 1:4 fidelity
ratio is an assumption; the cost is not a measured DFT runtime.

## Round accounting

For R acquisitions, the loop fits and evaluates rounds 0 through R. Round 0
uses initial labels; round R uses the final acquired batch. Intermediate round
`selected_queries.csv` describes the labels acquired **after that round's fit**.
Consequently, they appear in the next round's training records.

In `state.json`, `training_queries` describes the saved model's training set;
after a completed query, `oracle_state` also includes the newly acquired labels.
The root metrics row's `cumulative_cost` is the cost corresponding to that fit,
including initial labels. `cost_after_query` records the subsequent ledger cost.
This distinction matters when drawing error-versus-cost curves.

Random runs omit acquisition-score and variance files. LCMD alone writes
backbone embeddings. The final round has no new queries. A failed/interrupted
run leaves its state and files for diagnosis, but must not be interpreted as a
completed R-round experiment.

## Development and checks

Run these checks from the repository root after installing the package.

```bash
python -m unittest discover -s tests -v
python -m unittest discover -s scripts/data_preparation -p 'test_*.py' -v
```

The second command includes data-curation checks and needs the `data` extra.
Use a branch and PR for course-repository changes.
Package development primarily happens in [dxz222/mfip](https://github.com/dxz222/mfip).
This checkout copies `src/mfip/` from commit
`7ca84a22e1a7f8981c106cd9042c2eed35cba8bc`; teammates can edit it here without
access to that private repository. Before copying a newer version, reconcile any
course-side changes and update this source commit. The original active-learning
workflow by tab-h (course PR #2) is credited in the adapted loop. Previous code
and environment lock files remain available in Git history.
