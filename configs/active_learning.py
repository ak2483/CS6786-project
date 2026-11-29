"""Annotated configuration for the course multi-fidelity AL benchmark.

Edit the values below, then inspect the resolved experiment before training:
    python scripts/training/run_active_learning.py --list
    python scripts/training/run_active_learning.py --suite k100_r10 --experiment cfvr_forces_lcmd --check

Run the same command without --check to train one experiment. Use --config PATH
for an alternative configuration. Keep this file in configs/ (or adjust the root
below when copying it elsewhere). Select a fresh output_root for a new study.
The values here describe this project's tested setup, not universal optima.

The public training, inference, normalization, cost, and selection options are
listed explicitly. avg_num_neighbors is computed by the entry scripts. Optimizer
internals and readout architecture are implemented in the package, not exposed
as additional options here. See docs/configuration.md for the package API.
"""
from dataclasses import dataclass, replace
from pathlib import Path

from mfip import TrainingConfig, InferenceConfig
from mfip.data import NormalizationConfig
from mfip.active_learning import CostModel, SelectionConfig, ActiveLearningConfig


# 1. Data, initial labels, and output location
# training_root locates this checkout; data_root is the parent containing data/.
# dataset_name accepts altan_dataset_screened (current study) or
# altan_dataset_original (original baseline). Dataset splits are read from the
# frozen manifests, not regenerated here.
# run_id selects an initial set in seed_manifest.json. run_0 has 100 structures
# with both labels (200 labels); screened run_1 has 99, so check repeat sizes.
# output_root/schedule/experiment is created for each run. Existing directories
# are rejected; choose a new root rather than overwriting another study.
training_root = Path(__file__).resolve().parents[1]
data_root = training_root
dataset_name = "altan_dataset_screened"
run_id = "run_0"
output_root = training_root / "outputs/active_learning/huber_matched"

# 2. Model architecture
# avg_num_neighbors is computed from unique INITIAL training structures at the
# chosen cutoff by both entry scripts, then held fixed across AL rounds.
# Do not add avg_num_neighbors here: the scripts already pass that argument.
# Shared NequIP backbone, separate PBE/r2SCAN scalar readouts; no stress loss.
model_parameters = dict(
    # Atomic numbers defining the model type order: Al, Ca, Ga, Ge, Hf, In, K, Li,
    # Mg, Na, O, Si, Sn, Ti, Zn, Zr. Include every element used for training/prediction.
    # Keep the order fixed within an experiment; changing it requires a new model.
    species=(13, 20, 31, 32, 72, 49, 19, 3, 12, 11, 8, 14, 50, 22, 30, 40),
    # Neighbor cutoff in angstrom. Larger values include more environments but
    # increase graph size and compute. Check memory before increasing beyond 5.0.
    cutoff=5.0,
    # Number of interaction layers. More layers extend message passing and
    # increase model capacity, training time, and memory.
    num_layers=3,
    # Feature multiplicity/width. Start with 32; increasing it is a capacity
    # experiment and can substantially increase memory use.
    num_features=32,
    # Maximum spherical-harmonic degree: 0 uses scalar angular channels only;
    # 1 includes vector channels. Larger degrees add angular detail at higher cost.
    l_max=1,
    # NequIP parity-channel setting. False uses the restricted parity choice;
    # True enables the fuller parity representation. Keep fixed when comparing AL.
    parity=False,
    # Number of radial Bessel basis functions (NequIP num_bessels). More basis
    # functions give a richer distance representation.
    num_basis=8,
    # Depth of the interaction radial MLP (NequIP radial_mlp_depth).
    # This is not the number of energy-readout heads.
    invariant_layers=2,
    # Width of that radial MLP (NequIP radial_mlp_width). Increase only with
    # a capacity/memory check; 64 is the current small-model setting.
    invariant_neurons=64,
    # Model precision: "float32" or "float64". Float64 uses more memory and
    # compute; this option does not enable mixed precision.
    dtype="float32",
)

# 3. Energy references and output scales (separate for each fidelity)
normalization_config = NormalizationConfig(
    # Energy-reference method, separately for each fidelity:
    # "isolated_atom": bundled atomic references; use for compatible DFT totals.
    # "composition_fit": fit elemental references from revealed training energies.
    # "per_atom_mean": mean E/N shared by all elements within each fidelity.
    # "provided": supply your own elemental references through shifts.
    shift_method="isolated_atom",
    # Used by isolated_atom; currently only "matpes" is supported, read locally
    # from package resources. Other references use shift_method="provided".
    reference_source="matpes",
    # Only affects composition_fit: "per_atom" fits E/N against composition
    # fractions; "total_energy" fits total E against atom counts. The latter gives
    # large structures more influence for equal per-atom residuals.
    fit_weighting="per_atom",
    # Only for provided: {"pbe": {"Al": ..., "O": ..., ...},
    # "r2scan": {"Al": ..., "O": ..., ...}}, in eV per atom of that element.
    # Supply all configured elements for both fidelities; otherwise keep None.
    shifts=None,
    # "per_type_forces_rms": force-component RMS per element and fidelity.
    # "forces_rms": one shared force-component RMS per fidelity. Statistics use
    # revealed training labels only, recomputed for each round. Active heads need
    # positive RMS and force coverage; per-type scaling needs every model element.
    # These scale atomic energy outputs; forces follow by differentiation.
    scale_method="per_type_forces_rms",
)

# 4. Training: three independent members, fresh weights each round
# Adam is currently fixed in the trainer; optimizer betas/eps/weight decay,
# warmup, and gradient accumulation are not configurable through this file.
training_config = TrainingConfig(
    # Maximum epochs per member per round, not the number of AL rounds.
    # Early stopping can finish sooner; 100 is the current tested upper limit.
    epochs=100,
    # Number of labeled structure-fidelity records per optimizer step.
    # PBE and r2SCAN labels for one geometry are separate records. Lower this for
    # GPU memory pressure; changing it also changes optimization and step counts.
    batch_size=5,
    # Initial Adam learning rate. 0.01 comes from our stability experiments.
    # For a new dataset/model, recheck convergence rather than assuming transfer.
    learning_rate=0.01,
    # Training device: "cuda", "cuda:0", "cpu", or "auto". Explicit CUDA
    # raises if unavailable; only auto falls back. CPU requires parallel=False.
    device="cuda",
    # One seed per ensemble member, controlling initialization and shuffling.
    # At least two distinct seeds are required. All members use the same labels;
    # these are not independent AL repeats. Each round reuses these seeds and
    # trains fresh weights. More members improve uncertainty sampling at more cost.
    member_seeds=(6786, 2473, 9105),
    # True launches member processes on the SAME CUDA device, not one GPU
    # per member or distributed training. False trains members sequentially;
    # use it when GPU memory is tight or for CPU runs.
    parallel=True,
    # Console logging interval in epochs; 0 silences progress prints.
    # Per-epoch metrics are still saved, so this does not thin the learning curve.
    log_every=10,

    # Coefficient on the mean per-atom energy loss. Set 0 to omit this loss
    # term; weights must be nonnegative and at least one must be positive.
    energy_weight=1.0,
    # Coefficient on the mean Cartesian force-component loss. The current
    # 1:5 E:F weighting emphasizes forces; validate both errors when changing it.
    # These training weights do not control energy/forces acquisition selection.
    force_weight=5.0,
    # "huber" or "mse" for both energy and force losses. Huber is quadratic
    # near zero and linear for large residuals; it reduces large-error influence.
    loss_type='huber',
    # Huber transition in eV/atom, applied to (E_pred - E_DFT)/N.
    # Inactive for mse. Choose from residual scales and validation experiments,
    # not a fixed percentage of MAE; smaller delta downweights large errors more.
    huber_delta_energy=0.15,
    # Huber transition in eV/angstrom per Cartesian force component.
    # This is an error threshold, not a cutoff on the DFT force magnitude.
    # Standard Huber is used (not divided by delta); changing delta also changes
    # the large-residual gradient magnitude and the effective E/F balance.
    huber_delta_force=0.2,
    # Maximum global L2 gradient norm before the optimizer step; None disables
    # clipping. This is norm clipping, not elementwise value clipping, and does
    # not directly bound Adam parameter updates. Check clipping frequency if tuned.
    gradient_clip_norm=1.0,
    # EMA coefficient updated after each optimizer step; None disables EMA.
    # Validation and best checkpoints use EMA weights when enabled. Values closer
    # to 1 smooth more strongly but adapt more slowly.
    ema_decay=0.999,

    # Validation metric minimized for best checkpoint, LR scheduling and
    # early stopping: "loss" follows the weighted training criterion;
    # "weighted_mae" is the mean of total-energy MAE (eV) and force-component
    # MAE (eV/angstrom), across available labels/fidelities. Despite its name,
    # it does not apply the 1:5 loss weights and is not per-atom energy MAE.
    # Keep the monitor fixed across compared strategies.
    monitor='weighted_mae',
    # Whether the untrained epoch-0 model can enter best-model selection and
    # stopping/scheduler decisions. False still logs its metrics.
    monitor_initial=False,
    # Stop after this many epochs without a sufficiently improved monitored
    # score. None disables early stopping. Leave time for LR reductions to help.
    patience=20,
    # Absolute improvement required to reset the early-stopping counter,
    # in the monitor units. Best checkpoints still save every strict improvement;
    # this threshold only changes early stopping, not best-checkpoint selection.
    early_stopping_min_delta=0.001,

    # ReduceLROnPlateau multiplier: a reduction sets lr <- lr * factor.
    # Use a value in (0,1); None disables the learning-rate scheduler.
    scheduler_factor=0.6,
    # Number of tolerated epochs without a scheduler-qualified improvement
    # before an LR reduction. Usually shorter than early-stopping patience.
    scheduler_patience=5,
    # Relative improvement threshold for LR scheduling: 0.2 means a score
    # must be more than 20% below the scheduler best to reset its plateau counter.
    # It is not an absolute error tolerance; smaller values count smaller gains.
    scheduler_threshold=0.2,
    # Lower bound on the scheduled learning rate. Must be nonnegative and
    # no greater than the initial learning_rate.
    scheduler_min_lr=1e-06,
)

# 5. Inference and feature extraction
inference_config = InferenceConfig(
    # Structures per pool-prediction batch. Lower it to reduce force-inference
    # memory; this does not change the training batch size.
    prediction_batch_size=8,
    # Structures per backbone-feature extraction batch, used by LCMD.
    # Tune for available memory independently of prediction_batch_size.
    embedding_batch_size=8,
    # Device for saved-model inference: "cuda", "cuda:N", "cpu", or "auto".
    # Set consistently with available hardware; it can differ from training.
    device="cuda",
)

# 6. Query costs (one fixed definition for acquisition and accounting)
cost_model = CostModel(
    # "uniform": every query costs 1 (useful for query-count/debug studies).
    # "fidelity_only": cost=rho_f. "structure_aware": cost=
    # rho_f * Nk**kpoint_exponent * Ne**electron_exponent * V**volume_exponent.
    # Costs are proxies in arbitrary units, NOT seconds. Use one fixed definition
    # for scoring and accounting. Random sampling ignores cost for selection,
    # but its queried labels are still charged to the same cost ledger.
    method="structure_aware",
    # PBE fidelity multiplier rho_PBE; positive. Ignored in uniform mode.
    pbe_cost=1.0,
    # r2SCAN multiplier rho_HF; 4 encodes the assumed 4:1 ratio for the
    # same geometry, not a measured runtime guarantee. Ignored in uniform mode.
    r2scan_cost=4.0,
    # Reciprocal-space spacing in inverse angstrom for reconstructing a full
    # k-point mesh from the cell. Smaller spacing increases Nk. Match calculation
    # settings; do not tune this as a model-accuracy parameter. Structure-aware only.
    kspacing=0.22,
    # Exponent of the neutral-cell valence-electron count Ne, using bundled
    # MatPES pseudopotential ZVAL values. Structure-aware mode supports the 16
    # project elements in fully periodic neutral cells.
    electron_exponent=0.636,
    # Exponent of cell volume V in angstrom cubed. Together with the electron
    # exponent, this is a timing approximation, not a universal scaling law.
    volume_exponent=1.342,
    # Exponent of the FULL k-point mesh size Nk (not irreducible k points).
    # 1 assumes linear dependence; fixed ENCUT/hardware prefactors are omitted.
    kpoint_exponent=1.0,
)

# 7. Acquisition and batch-selection template
# experiments below creates independent variants via dataclasses.replace;
# edit a variant there to change its method/target/batch choice.
selection_defaults = SelectionConfig(
    # "random", "predictive_variance" (PV), or
    # "cross_fidelity_variance_reduction" (CFVR). PV scores disagreement at the
    # queried fidelity; CFVR estimates reduction in HF uncertainty using paired
    # member covariance. PV/CFVR divide utility by the configured query cost.
    method="cross_fidelity_variance_reduction",
    # "energy": per-atom energy; "forces": mean over force components per
    # structure. Select one, not a combined E/F score. Ignored by random.
    # Componentwise force CFVR is a proxy, not full joint variance reduction.
    target_quantity="forces",
    # Target fidelity for CFVR: "r2scan" here (also accepts "pbe").
    # Does not restrict queries to HF. Ignored by the PV and random paths.
    hf_fidelity="r2scan",
    # Structures queried per batch, one fidelity per structure in that batch.
    # The AL loop requires exactly K eligible distinct structures; no remaining
    # cost budget is imposed. The selected schedule below overrides this value.
    k=100,
    # "independent": rank by score without batch diversity (or random sampling).
    # "weighted_lcmd": choose diverse structures using backbone scalar features
    # with mean pooling. Random requires independent; Random x LCMD is unsupported.
    batch_method="weighted_lcmd",
    # LCMD only: "batch_only" starts at the highest acquisition score, then uses
    # this batch's selected structures as centers. Historical LF labels do not
    # create zero-distance centers that suppress eligible HF upgrades.
    # "training_and_batch" also initializes centers from historical training
    # structures; use it to compare with the previous center rule.
    lcmd_center_mode="batch_only",
    # LCMD only: weight each squared distance by the acquisition score when
    # summing a cluster priority. False uses unweighted squared distances.
    weight_clusters=True,
    # LCMD only: use score * squared distance to choose within the selected
    # cluster. False uses distance alone. Both False still gives geometric LCMD,
    # not random sampling. The best eligible fidelity is retained per structure.
    weight_points=True,
    # Random only: "pbe", "r2scan", or "random". The last samples structures
    # uniformly, then samples uniformly among each chosen structure's eligible
    # fidelities; it does not sample all structure-fidelity pairs uniformly.
    random_fidelity="random",
    # Random acquisition seed; the loop derives a separate stream per round.
    # Does not initialize models or change the initial dataset. Changing only
    # this value does not create a new deterministic PV/CFVR experiment.
    seed=6786,
)

# Number of acquisitions, excluding the initial fit; rounds=0 fits only seeds.
# The CLI replaces this with the selected schedule's rounds. Each acquisition
# is followed by another fresh fit, so R acquisitions require R+1 fits.
loop_config = ActiveLearningConfig(rounds=10)

@dataclass(frozen=True)
class AcquisitionSchedule:
    # Distinct structures per acquisition batch; one label per structure.
    k: int
    # Number of acquisitions, excluding initial fit.
    rounds: int


# 8. Experiment schedules and policy variants
# Set the actual CLI batch size and acquisition count in this table. Its k and
# rounds override selection_defaults.k and loop_config.rounds, respectively.
# --suite chooses a schedule; --experiment chooses one policy (one invocation
# runs one combination, not the entire table). --task-index selects a combination
# using schedule insertion order followed by policy insertion order.
# Each schedule runs all eleven policies with identical initial data and seeds.
# Both schedules acquire 1000 new labels, excluding the 200 initial labels.
# The final fit follows the final acquisition: 11 or 6 fresh ensemble fits.
# Equal label counts do not imply equal unique structures or equal total cost.
# A structure can receive its other-fidelity label in a later round.
schedules = {
    "k100_r10": AcquisitionSchedule(k=100, rounds=10),
    "k200_r5": AcquisitionSchedule(k=200, rounds=5),
}

# Policy insertion order defines the index within each schedule (0 to 10).
# replace(...) copies the template and overrides only the named fields.
# Keep paired comparisons on the same run_id, member_seeds and training setup.
# Random selection ignores target_quantity and the LCMD weight switches.
experiments = {
    "random_pbe": replace(selection_defaults,
        method="random", batch_method="independent", random_fidelity="pbe"),
    "random_r2scan": replace(selection_defaults,
        method="random", batch_method="independent", random_fidelity="r2scan"),
    "random_mf": replace(selection_defaults,
        method="random", batch_method="independent", random_fidelity="random"),

    "pv_energy_independent": replace(selection_defaults,
        method="predictive_variance", target_quantity="energy", batch_method="independent"),
    "pv_energy_lcmd": replace(selection_defaults,
        method="predictive_variance", target_quantity="energy", batch_method="weighted_lcmd"),
    "pv_forces_independent": replace(selection_defaults,
        method="predictive_variance", target_quantity="forces", batch_method="independent"),
    "pv_forces_lcmd": replace(selection_defaults,
        method="predictive_variance", target_quantity="forces", batch_method="weighted_lcmd"),

    "cfvr_energy_independent": replace(selection_defaults,
        method="cross_fidelity_variance_reduction", target_quantity="energy", batch_method="independent"),
    "cfvr_energy_lcmd": replace(selection_defaults,
        method="cross_fidelity_variance_reduction", target_quantity="energy", batch_method="weighted_lcmd"),
    "cfvr_forces_independent": replace(selection_defaults,
        method="cross_fidelity_variance_reduction", target_quantity="forces", batch_method="independent"),
    "cfvr_forces_lcmd": replace(selection_defaults,
        method="cross_fidelity_variance_reduction", target_quantity="forces", batch_method="weighted_lcmd"),
}
