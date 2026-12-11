# CS6786 · Multi-fidelity interatomic potentials

Learn an accurate r²SCAN potential-energy surface using PBE and r²SCAN data,
with cost-aware active learning on paired MatPES binary oxides.

MFIP combines a shared NequIP backbone with separate fidelity heads and ensemble
uncertainty estimates. The project compares random sampling, predictive variance,
and cross-fidelity variance reduction, with independent or diversity-aware batch
selection. Precomputed DFT labels serve as an offline oracle for these experiments.

## Installation

Use Python 3.13. From the repository root:

```bash
python -m pip install -e '.[nequip,experiments]'
```

For GPU training, install a PyTorch build compatible with your CUDA environment
before running this command. Dependencies are defined in [pyproject.toml](pyproject.toml).

## Getting started

Start with Tutorial 01, then use Tutorial 02 for the active-learning loop.

| Task | Notebook |
|---|---|
| Train an ensemble and inspect predictions | [01 · Ensemble training](tutorials/01_train_nequip_ensemble.ipynb) |
| Select new data and retrain over multiple rounds | [02 · Active learning](tutorials/02_active_learning.ipynb) |
| Compare saved experiment results | [03 · Benchmark analysis](tutorials/03_benchmark_analysis.ipynb) |

The [annotated configuration](configs/active_learning.py) explains the model,
training, acquisition, and batch-selection parameters. For command-line runs
and the active-learning benchmark setup, see the [experiment guide](docs/active_learning.md).

## Data

The repository includes the original Altan dataset (2,496 structures) and a
screened version (2,486 structures), with paired PBE/r²SCAN energy and force
labels. Examples default to **`altan_dataset_screened`**. Both versions include
fixed acquisition-pool, validation, test, and initial-training assignments.
See the [data guide](docs/data.md) for formats, screening, and preparation.

## Repository map

```text
src/         MFIP models, training, inference, and active learning
configs/     experiment settings
scripts/     data preparation, training, and evaluation
tutorials/  guided notebooks
data/       datasets and their loading interface
docs/       usage guides and project documents
tests/      package and integration tests
```

## Documentation

- [1:3 cost-ratio sensitivity results](results/ratio3_k200_r5/report.txt): four
  force-based PV/CFVR experiments at K=200 × 5, with test metrics, repriced random
  baselines, comparison figures, and experiment settings.
- [Model and package usage](docs/model.md)
- [Configuration reference](docs/configuration.md)
- [Training and active-learning behavior](docs/workflows.md)
- [Course proposals and planning notes](docs/project/)

Built on [NequIP](https://github.com/mir-group/nequip). Package provenance,
workflow attribution, and developer checks are recorded in the
[development notes](docs/workflows.md#development-and-checks).
