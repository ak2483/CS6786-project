"""Matched-label Huber benchmark: 22 policies/schedules, 1000 new labels each."""
from dataclasses import dataclass, replace
from pathlib import Path

from mfip import TrainingConfig, InferenceConfig
from mfip.data import NormalizationConfig
from mfip.active_learning import CostModel, SelectionConfig, ActiveLearningConfig


# Data, initial labels, and output location
training_root = Path(__file__).resolve().parents[1]
data_root = training_root
dataset_name = "altan_dataset_screened"
run_id = "run_0"
output_root = training_root / "outputs/active_learning/huber_matched"

# Backbone: average neighbors are computed from the initial training structures.
model_parameters = dict(
    species=(13, 20, 31, 32, 72, 49, 19, 3, 12, 11, 8, 14, 50, 22, 30, 40),
    cutoff=5.0,
    num_layers=3,
    num_features=32,
    l_max=1,
    parity=False,
    num_basis=8,
    invariant_layers=2,
    invariant_neurons=64,
    dtype="float32",
)

# Separate energy references and scales for each fidelity
normalization_config = NormalizationConfig(
    shift_method="isolated_atom",
    reference_source="matpes",
    fit_weighting="per_atom",
    shifts=None,
    scale_method="per_type_forces_rms",
)

# Three members share one GPU; every round starts from scratch.
training_config = TrainingConfig(
    epochs=100,
    batch_size=5,
    learning_rate=0.01,
    device="cuda",
    member_seeds=(6786, 2473, 9105),
    parallel=True,
    log_every=10,

    energy_weight=1.0,
    force_weight=5.0,
    loss_type='huber',
    huber_delta_energy=0.15,
    huber_delta_force=0.2,
    gradient_clip_norm=1.0,
    ema_decay=0.999,

    monitor='weighted_mae',
    monitor_initial=False,
    patience=20,
    early_stopping_min_delta=0.001,

    scheduler_factor=0.6,
    scheduler_patience=5,
    scheduler_threshold=0.2,
    scheduler_min_lr=1e-06,
)

inference_config = InferenceConfig(
    prediction_batch_size=8,
    embedding_batch_size=8,
    device="cuda",
)

# One cost definition for both acquisition and accounting (arbitrary units).
cost_model = CostModel(
    method="structure_aware",
    pbe_cost=1.0,
    r2scan_cost=4.0,
    kspacing=0.22,
    electron_exponent=0.636,
    volume_exponent=1.342,
    kpoint_exponent=1.0,
)

# One hundred distinct structures per batch, one queried fidelity per structure.
selection_defaults = SelectionConfig(
    method="cross_fidelity_variance_reduction",
    target_quantity="forces",
    hf_fidelity="r2scan",
    k=100,
    batch_method="weighted_lcmd",
    weight_clusters=True,
    weight_points=True,
    random_fidelity="random",
    seed=6786,
)

# Ten acquisitions plus the initial fit: eleven fresh ensemble fits.
loop_config = ActiveLearningConfig(rounds=10)

@dataclass(frozen=True)
class AcquisitionSchedule:
    k: int
    rounds: int


# Each schedule runs all eleven policies with identical initial data and seeds.
# Both schedules acquire 1000 new labels, excluding the 200 initial labels.
# The final fit follows the final acquisition: 11 or 6 fresh ensemble fits.
schedules = {
    "k100_r10": AcquisitionSchedule(k=100, rounds=10),
    "k200_r5": AcquisitionSchedule(k=200, rounds=5),
}

# Policy insertion order defines the index within each schedule (0 to 10).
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
