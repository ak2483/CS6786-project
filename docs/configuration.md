# Configuration reference

For a runnable example with parameter meanings, supported choices, units, and
selection guidance, start with the
[annotated experiment configuration](../configs/active_learning.py).

Values below describe the current implementation. See the linked source for
validation rules. The APIs accept overrides and validate supported choices.
Fields with `None` use Python `None`, not the string `"None"`.


## TrainingConfig

[Source](../src/mfip/training/config.py)

| Field | Default | Meaning |
|---|---|---|
| `epochs` | `100` | Maximum epochs per fit; early stopping may end sooner. |
| `batch_size` | `5` | Structure–fidelity records per optimizer batch. |
| `learning_rate` | `0.01` | Initial Adam learning rate. |
| `device` | `'cpu'` | Training device; CPU, explicit CUDA, or `auto`. Only `auto` falls back to CPU. |
| `patience` | `20` | Epochs without a sufficient monitored improvement; `None` disables early stopping. |
| `energy_weight` | `1.0` | Weight of the per-atom energy loss. |
| `force_weight` | `5.0` | Weight of the force-component loss. |
| `loss_type` | `'huber'` | `huber` or `mse`. |
| `huber_delta_energy` | `0.15` | Huber transition in eV/atom; inactive for MSE. |
| `huber_delta_force` | `0.2` | Huber transition in eV/Å per component; inactive for MSE. |
| `scheduler_factor` | `0.6` | ReduceLROnPlateau learning-rate multiplier; `None` disables scheduling. |
| `scheduler_patience` | `5` | Scheduler patience in epochs; independent of early-stopping patience. |
| `scheduler_min_lr` | `1e-06` | Lower learning-rate bound. |
| `ema_decay` | `0.999` | Optimizer-step EMA decay; `None` disables EMA. |
| `monitor` | `'weighted_mae'` | `weighted_mae` or `loss`; uses validation when provided, otherwise training. |
| `early_stopping_min_delta` | `0.001` | Absolute sufficient-improvement threshold for the selected monitor. |
| `scheduler_threshold` | `0.2` | Relative improvement threshold (0.2 means 20%) for the scheduler. |
| `monitor_initial` | `False` | Whether untrained epoch 0 participates in selection and stopping. |
| `gradient_clip_norm` | `1.0` | Global gradient L2 norm cap before Adam; `None` disables clipping. |
| `member_seeds` | `(6786, 6787, 6788)` | Initialization/shuffle seed per independent ensemble member. |
| `parallel` | `False` | One process per member on a shared CUDA GPU; requires a run directory. |
| `log_every` | `0` | Epoch logging interval; 0 disables periodic console reports. |

## ModelConfig

[Source](../src/mfip/models/config.py)

| Field | Default | Meaning |
|---|---|---|
| `species` | `(13, 20, 31, 32, 72, 49, 19, 3, 12, 11, 8, 14, 50, 22, 30, 40)` | Ordered atomic-number list; must match the dataset/model atom types. |
| `cutoff` | `5.0` | Neighbor cutoff in Å. |
| `num_layers` | `3` | NequIP interaction layers. |
| `num_features` | `32` | Feature multiplicity. |
| `l_max` | `1` | Maximum angular order. |
| `num_basis` | `8` | Radial basis count. |
| `invariant_layers` | `2` | Invariant radial-network depth. |
| `invariant_neurons` | `64` | Invariant radial-network hidden width. |
| `avg_num_neighbors` | `38.187961985216475` | Historical reference statistic; compute and supply for your training data/cutoff. |
| `dtype` | `'float32'` | `float32` or `float64`. |
| `parity` | `False` | Enable parity-dependent representations. |

## NormalizationConfig

[Source](../src/mfip/data/config.py)

| Field | Default | Meaning |
|---|---|---|
| `shift_method` | `'isolated_atom'` | `isolated_atom`, `composition_fit`, `per_atom_mean`, or `provided`. |
| `reference_source` | `'matpes'` | Bundled isolated-atom reference source; currently `matpes`. |
| `fit_weighting` | `'per_atom'` | For composition fitting: `per_atom` or `total_energy` residuals. |
| `shifts` | `None` | Required mapping only for `shift_method="provided"`. |
| `scale_method` | `'per_type_forces_rms'` | `per_type_forces_rms` or `forces_rms`, computed separately per fidelity. |

## InferenceConfig

[Source](../src/mfip/inference.py)

| Field | Default | Meaning |
|---|---|---|
| `prediction_batch_size` | `8` | Structures per prediction batch. |
| `embedding_batch_size` | `8` | Structures per embedding-extraction batch. |
| `device` | `'auto'` | Inference device; `auto` chooses CUDA when available, otherwise CPU. |

## SelectionConfig

[Source](../src/mfip/active_learning/config.py)

| Field | Default | Meaning |
|---|---|---|
| `method` | `'cross_fidelity_variance_reduction'` | `random`, `predictive_variance`, or `cross_fidelity_variance_reduction`. |
| `target_quantity` | `'forces'` | `energy` (per atom) or `forces` (components). |
| `hf_fidelity` | `'r2scan'` | Target fidelity for CFVR. |
| `k` | `50` | Queries per batch, with distinct structures within the batch; the loop requires K ≥ 1. |
| `batch_method` | `'weighted_lcmd'` | `independent` or `weighted_lcmd`; random requires independent. |
| `lcmd_center_mode` | `'batch_only'` | LCMD centers: current batch only; `'training_and_batch'` also starts from historical training structures. Ignored by independent/random selection. |
| `weight_clusters` | `True` | Weight LCMD cluster squared-distance sums by acquisition score. |
| `weight_points` | `True` | Weight within-cluster squared-distance selection by acquisition score. |
| `random_fidelity` | `'random'` | Random policy: `random`, `pbe`, or `r2scan`. |
| `seed` | `6786` | Selection seed; the loop derives a separate random stream for each round. |

## ActiveLearningConfig

[Source](../src/mfip/active_learning/config.py)

| Field | Default | Meaning |
|---|---|---|
| `rounds` | `10` | Acquisitions, excluding the initial fit; R rounds produce R+1 fits. |

## CostModel

[Source](../src/mfip/active_learning/costs.py)

| Field | Default | Meaning |
|---|---|---|
| `method` | `'structure_aware'` | `uniform`, `fidelity_only`, or `structure_aware`. |
| `pbe_cost` | `1.0` | PBE fidelity multiplier; ignored by uniform cost. |
| `r2scan_cost` | `4.0` | r²SCAN fidelity multiplier; ignored by uniform cost. |
| `kspacing` | `0.22` | Reciprocal-space spacing used to reconstruct the full k-point mesh. |
| `electron_exponent` | `0.636` | Exponent of valence-electron count in structure-aware cost. |
| `volume_exponent` | `1.342` | Exponent of cell volume in structure-aware cost. |
| `kpoint_exponent` | `1.0` | Exponent of full-mesh k-point count in structure-aware cost. |

## Loss and monitoring

Energy residuals are `(predicted_total_energy - target_total_energy) / N`.
Force residuals are Cartesian component differences. Standard Huber is
`0.5*r**2` when `abs(r) <= delta`, and `delta*(abs(r) - 0.5*delta)` otherwise.
Each term is averaged over its observed labels/components. The combined loss
is `(energy_weight * energy_loss + force_weight * force_loss) /
(energy_weight + force_weight)`. There is no extra division by Huber delta.
MSE uses `r**2`, rather than Huber's small-residual `0.5*r**2` convention.

The checkpoint monitor `weighted_mae` is the arithmetic mean of available
total-energy MAE (eV) and force-component MAE (eV/Å), aggregated across fidelities.
It does not use the training E:F weights, is not HF-only, and is not a
dimensionless score. Per-fidelity energy MAE in reports uses eV/atom.

Every strict improvement can save `best.pt`. Early stopping uses a separate
reference: the score must improve by more than `early_stopping_min_delta` to
reset its patience counter. The learning-rate scheduler uses its own **relative**
threshold and patience. These are separate rules, even though they monitor the
same score. Training and inference MAEs remain in physical units.

Adam currently uses PyTorch defaults for betas, epsilon, and weight decay:
`(0.9, 0.999)`, `1e-8`, and `0`. These are not additional `TrainingConfig` fields.
Clipping bounds gradient norm, not the size of Adam's parameter update.

## Data-dependent values and execution

`ModelConfig.avg_num_neighbors` is a historical value from a reference split.
The package does not infer it when constructing `ModelConfig`; the caller should
compute it from the training structures at the selected cutoff. In the AL loop
it stays fixed with the supplied model configuration. Normalization statistics,
in contrast, are recomputed from revealed training records every round.

Training batch size counts structure–fidelity records. Prediction/embedding
batch sizes count structures. `parallel=True` runs independent ensemble members
on one CUDA device; it is not multi-GPU distributed training of one member.

The classmethod `TrainingConfig.nequip_tutorial(...)` remains available as an
existing convenience API. For new examples, use `TrainingConfig(...)` directly.

## Saving resolved values

Dataclass configurations can be converted to dictionaries with `dataclasses.asdict`.
`CostModel.to_dict()` also adds its definition version and units. The AL loop
saves configurations to `config.json`; numerical normalization and round state
are saved per round. See [workflow and output semantics](workflows.md).
