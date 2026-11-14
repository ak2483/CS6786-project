# Multi-fidelity NequIP and acquisition

This package implements a multi-fidelity interatomic potential and candidate selection.

- **Model:** A shared NequIP backbone with PBE and r2SCAN energy heads. Inputs are atomic species, positions, cell, and periodic boundary conditions; outputs are energies and energy-derived forces at both fidelities. Three independently trained models provide mean predictions and ensemble disagreement.
- **Acquisition:** Rank candidates by ensemble variance in energy per atom or forces at a specified fidelity, then return the top-k structure IDs, fidelities, and scores. Cost-aware fidelity selection and batch-diversity correction are not implemented.

## Layout

```text
src/mfip/          Models, data interfaces, training, and acquisition
configs/           Model and training settings
scripts/data/      Original data tools, relocated from scripts/
scripts/training/  Training and evaluation scripts
scripts/slurm/     Expanse job submission
tutorials/        Training and inference notebook
```

For data-tool commands in the original README, replace `scripts/<tool>.py` with `scripts/data/<tool>.py`.

## 1. Data

The existing benchmark supplies the initial training labels and validation records:

```python
from pathlib import Path
from training_data import Benchmark

ROOT = Path.cwd()
benchmark = Benchmark(ROOT)
oracle = benchmark.make_oracle("run_0")
records = oracle.training_records()
validation = benchmark.validation_records()
geometries = oracle.geometries()  # Structures without energy/force labels.
```

For another dataset, supply lists of ordinary dictionaries with these fields:

| Record | Required fields |
| --- | --- |
| Geometry | `structure_id` (unique string), `nsites` (N), `atomic_numbers` [N], `positions` [N,3] in angstrom, `cell` [3,3] in angstrom, `pbc` [3] |
| Training | Geometry fields + `fidelity` (`"pbe"` or `"r2scan"`) + `energy` (total eV) and/or `forces` [N,3] in eV/angstrom |

Each training record represents one structure-fidelity pair. Missing labels are masked; elements must be supported by the model configuration. Prediction needs only Geometry fields.

## 2. Train and save

This starts new training. On Expanse, run it inside a compute allocation.

```python
import yaml
from mfip import ModelConfig, TrainingConfig, train_ensemble

settings = yaml.safe_load((ROOT / "configs/seed_training_gpu.yaml").read_text())
options = TrainingConfig(**dict(settings["training"], device="auto"))
ensemble, metadata = train_ensemble(
    records, ModelConfig(**settings["model"]), validation,
    seeds=(6786, 6787, 6788), **options.to_kwargs(),
)
ensemble.save(ROOT / "outputs/my_ensemble", metadata)  # Use a new directory.
```

Members train sequentially here; `auto` uses CUDA when available, otherwise CPU. The configuration sets 4 layers, 32 features, `l_max=1`, LR 0.01, energy/force weights 1/5, and up to 500 epochs. Early-stopping patience is 300; the LR scheduler uses factor 0.8 and patience 30.

Alternatively, submit three parallel single-GPU tasks:

```bash
bash scripts/slurm/submit_members.sh
```

Check the account/partition in `scripts/slurm/train_members.sbatch` before submission. The helper prints the run directory and the command to finalize the ensemble after all members finish.

## 3. Load and predict

Skip training if checkpoints already exist. Load the ensemble saved above:

```python
import torch
from mfip import Ensemble

device = "cuda" if torch.cuda.is_available() else "cpu"
ensemble = Ensemble.load(ROOT / "outputs/my_ensemble", device=device)
pred = ensemble.predict(geometries[:2], batch_size=8, compute_forces=True)

hf = pred["fidelities"].index("r2scan")
energy = pred["energy_mean"][:, hf]      # [B], total eV per structure
energy_std = pred["energy_std"][:, hf]  # [B], ensemble std in eV
lo, hi = pred["atom_ptr"][:2]
forces = pred["forces_mean"][lo:hi, hf, :]  # [N_0, 3], first structure
force_std = pred["forces_std"][lo:hi, hf, :]  # Same shape, eV/angstrom
```

Outputs follow input structure order and fidelity order `("pbe", "r2scan")`. Forces are concatenated across structures; `atom_ptr` gives their boundaries. Use `compute_forces=False` for energies only. Force prediction needs autograd: do not wrap it in `torch.no_grad()`. Ensemble std measures disagreement, not calibrated confidence intervals.

For an existing complete run produced by the scripts or notebook, use this loading block instead (replace the path), then run the prediction lines above:

```python
from mfip import load_run

run = load_run(ROOT / "outputs/your_completed_run", device="auto")
ensemble = run.ensemble
oracle = run.restore_oracle(benchmark.make_oracle)
geometries = oracle.geometries()
```

This also restores which labels were already used, so the next selection excludes them. Neither loading method retrains the models.

## 4. Score and select top-k

```python
from mfip.active_learning import score_uncertainty, select_top_k

scores = score_uncertainty(
    ensemble, geometries, oracle.eligible_queries(),
    fidelity="r2scan", quantity="energy", batch_size=8,
)
selected = select_top_k(scores, k=10)
queries = [item.query for item in selected]  # [(structure_id, fidelity), ...]
for item in selected:
    print(item.structure_id, item.fidelity, item.score)
```

`quantity="energy"` uses per-atom energy variance, in `(eV/atom)^2`; `"forces"` uses variance averaged over atoms and Cartesian components, in `(eV/angstrom)^2`. For another data source, supply eligible `(structure_id, fidelity)` pairs excluding existing labels, and their geometries. Selection returns up to k candidates without acquiring labels or updating the dataset.
