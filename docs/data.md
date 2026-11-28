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
from training_data import Benchmark
benchmark = Benchmark(dataset_name="altan_dataset_screened")
# Original version, for reproducing the original data audits:
original = Benchmark(dataset_name="altan_dataset_original")
```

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

See [scripts/README.md](../scripts/README.md) for the original download, audit,
split and seed commands. They write the original `data/altan_dataset_original` version;
do not run them to regenerate the screened version. Raw source locations,
revisions and curation rules remain in `scripts/data_preparation/configs/sources.lock.json` and the policy
JSON files in the same `scripts/data_preparation/configs/` directory. Detailed force/contact diagnostics and coverage tables are generated
under `reports/`, which is ignored by Git and is not needed to load either dataset.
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
