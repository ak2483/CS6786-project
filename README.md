# CS6786 · Multi-fidelity interatomic potentials

Learn an accurate r²SCAN potential-energy surface using PBE and r²SCAN labels,
with cost-aware active learning on a paired MatPES binary-oxide dataset.
This repository includes the MFIP package, frozen datasets, runnable examples,
experiment configurations, and the course project's data-audit history.

## Installation

Use Python 3.13 in a dedicated environment. Install from this repository root:

```bash
# Training, notebooks and plotting
python -m pip install -e '.[nequip,experiments]'

# Alternatively, also include raw-data preparation and audit tools:
# python -m pip install -e '.[nequip,experiments,data]'

# Optional small CPU check:
python scripts/training/train_ensemble.py --pilot --output outputs/pilot
```

The pilot trains two small CPU members for two epochs. For GPU training,
install a PyTorch build compatible with your CUDA environment before installing
the package. All dependencies are declared in `pyproject.toml`. Nothing is
downloaded from the private MFIP repository.
To install only the training package: `python -m pip install -e '.[nequip]'`.

| Task | Entry point |
|---|---|
| Train and inspect an initial ensemble | [Tutorial 01](tutorials/01_train_nequip_ensemble.ipynb) |
| Run the full train–select–retrain loop | [Tutorial 02](tutorials/02_active_learning.ipynb) |
| Compare saved validation/test metrics | [Tutorial 03](tutorials/03_benchmark_analysis.ipynb) |
| Configure the 22 matched-label experiments | [configs/active_learning.py](configs/active_learning.py) |
| Use the package API | [Model guide](docs/model.md), [workflow reference](docs/workflows.md) |
| Understand data versions and screening | [Data guide](docs/data.md) |
| Find course proposals and planning notes | [Project documents](docs/project/) |

## Active-learning experiments

```bash
python scripts/training/run_active_learning.py --list
python scripts/training/run_active_learning.py --task-index 0 --check
# Starts training on the device specified in the configuration:
python scripts/training/run_active_learning.py --task-index 0
```

Eleven strategies are evaluated under K=100 × 10 acquisition rounds and
K=200 × 5 rounds. Each schedule acquires 1,000 new structure–fidelity labels.
Random uses PBE only, r²SCAN only, or randomly chosen fidelity. PV and CFVR
each use energy-only or forces-only scores, with independent or weighted LCMD
selection. Every round trains a fresh three-member ensemble on all revealed
labels, including a final fit after the last acquisition.

Data selection and bookkeeping use the same structure-aware cost model.
Cost is a proxy in arbitrary units, not measured DFT seconds. The model is
evaluated on held-out validation data; test evaluation is an explicit separate
command. See [experiment instructions](docs/active_learning.md).

## Repository map

```text
src/mfip/          reusable model, training, inference and selection code
training_data.py   versioned benchmark views and retrospective label oracle
configs/           shared experiment settings
scripts/           data preparation, training/evaluation, and Slurm entry points
tutorials/         three guided notebooks
data/processed/    original frozen course dataset
data/altan_dataset_screened/  screened dataset used by current experiments
reports/           original audit evidence and integration validation record
docs/              package/workflow guides and historical project documents
tests/             package and integration tests
outputs/           generated models, metrics and plots (created on demand; ignored by Git)
```

Both datasets are intentionally retained. The original contains 2,496 structures;
the screened version contains 2,486. Current examples select the screened
version explicitly. Raw MatPES download/curation requires the additional
`data` optional dependency group; it is not needed to train on the
included frozen datasets.

## Development and checks

```bash
python -m unittest discover -s tests -v
python -m unittest discover -s scripts/data -p 'test_*.py' -v
```

The second command includes data-curation checks and needs the `data` extra.
Use a branch and PR for course-repository changes.
Package development primarily happens in [dxz222/mfip](https://github.com/dxz222/mfip).
This checkout copies `src/mfip/` from commit
`545282486eb09caa3b3ba168bed0fecf0e08fa22`; teammates can edit it here without
access to that private repository. Before copying a newer version, reconcile any
course-side changes and update this source commit. The original active-learning
workflow by tab-h (course PR #2) is credited in the adapted loop. Previous code
and environment lock files remain available in Git history.
