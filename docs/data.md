# Data versions and provenance

The frozen course dataset is derived from paired MatPES PBE/r²SCAN calculations
for binary oxides. Geometry-only candidate records and hidden labels are stored
separately. Total energies are in eV; forces are Cartesian components in eV/Å.
They are not formation energies or per-atom energies.

| Version | All structures | Acquisition pool | Validation | Test |
|---|---:|---:|---:|---:|
| `altan_dataset_original` | 2496 | 1747 | 375 | 374 |
| `altan_dataset_screened` | 2486 | 1745 | 374 | 367 |

Current examples use `altan_dataset_screened`. These files were copied unchanged
from the project's completed data-preparation pipeline. Screening removes
structures from the original split assignments rather than resplitting them.
The exact criteria and before/after counts are recorded in
[screening_summary.json](../data/altan_dataset_screened/screening_summary.json);
[structure_quality.csv](../data/altan_dataset_screened/structure_quality.csv)
contains the per-structure screening measurements. Original labels, splits,
seeds and the required curation summary remain under `data/altan_dataset_original/`.

```python
from data.interface import Benchmark
benchmark = Benchmark(dataset_name="altan_dataset_screened")
# Original version, for reproducing the original data audits:
original = Benchmark(dataset_name="altan_dataset_original")
```

The reader and offline oracle live in `data/interface.py`. The two frozen datasets
are installed alongside this interface, so `Benchmark()` also works outside the
checkout's working directory. For external data, `Benchmark(root=PATH)` expects
`PATH/data/<dataset_name>/` with the same files and manifests.

Each version contains geometry and paired-label JSONL files, separate label
stores for each split, and split/seed/curation manifests. The adapter checks
manifest hashes, parent/curation-group separation and seed membership before
exposing data. The initial `run_0` has 100 structures with both fidelity labels.
Screening left `run_1` with 99 initial structures; it is intentionally not silently
refilled. Current experiments use `run_0`; choose or repair a different seed set
explicitly before comparing repeated experiments with equal initial counts.
Selection receives geometries and eligible query IDs; labels are revealed only
through the oracle. Validation/test labels never enter acquisition or normalization.

## Reproducing the original preparation

Run preparation commands from the repository root after installing the data
extra:

```bash
python -m pip install -e '.[data]'
```

The inputs in `scripts/data_preparation/configs/` pin source revisions
(`sources.lock.json`) and define curation, split, and initial-seed policies
(`curation_policy.json`, `split_policy.json`, and `seed_policy.json`).

| Script in `scripts/data_preparation/` | Purpose |
|---|---|
| `download_data.py` | Download pinned source files and verify their checksums |
| `audit_data.py` | Audit structures, paired labels, duplicates, and composition |
| `review_curation.py` | Review force/contact flags and group related parent structures |
| `prepare_splits.py` | Prepare frozen group-disjoint pool/validation/test splits |
| `prepare_seeds.py` | Select shared initial training structures without reading labels |
| `prepare_label_stores.py` | Separate reference labels by split |
| `check_training_data.py` | Check initial labels, oracle queries, replay, and batching without training |

The original preparation sequence is:

```bash
python scripts/data_preparation/download_data.py
python scripts/data_preparation/audit_data.py
python scripts/data_preparation/review_curation.py
python scripts/data_preparation/prepare_splits.py
python scripts/data_preparation/prepare_seeds.py
python scripts/data_preparation/prepare_label_stores.py
python scripts/data_preparation/check_training_data.py
```

These commands prepare `data/altan_dataset_original/`; they do not regenerate
`altan_dataset_screened`. Existing frozen datasets can be loaded directly without
rerunning preparation. Review the policies and output locations before running
writers against an existing dataset. Downloaded raw files and diagnostic reports
are ignored by Git. Force/contact diagnostics and coverage tables are written to
`reports/` on demand and are not required for training. The final check command
validates the original dataset's oracle and cost invariants without training.

The original audit found 2,496 paired structures across 15 oxide systems and
365 parent materials, with ten large-force structures flagged but initially
retained. The screened version removes ten structures. Persisted curation groups
keep the identified cross-parent matches in the same split.

Each dataset contains its required `curation_summary.json`; there is no fallback
to `reports/`. Frozen JSON manifests may retain historical `data/processed/...`
provenance strings. The loader resolves their label-store filenames inside the
selected dataset directory. Renaming the folder does not rewrite data, splits,
seed manifests or their hashes. Earlier detailed reports remain in Git history.

The screening notebook is maintained in the main course workspace's
`data_preparation/03_check_data_quality.ipynb`; this repository distributes its
frozen screened output and screening evidence, not the entire exploratory
workspace. Changing the screening means producing a new coherent dataset
version (labels, manifests and seeds together), not editing one JSONL in place.
