# CS 6786: paired binary-oxide data preparation

The official scope is in `CS 6786 Proposal.pdf`. The initial data audit reproduces
the proposed **2,496 unique PBE/r²SCAN pairs**, covering **365 parent materials**
across all 15 selected oxide systems. See [the audit report](reports/data_audit.md)
and [per-system counts](reports/systems.csv).

The ongoing [training data preparation plan](TRAINING_DATA_PLAN.md) records the
next steps and concise preparation notes. Curation retains all 2,496 structures and
adds geometry-based split constraints: seven cross-parent near-match pairs join
14 parents, giving **358 indivisible split groups** across the 365 parents.
The frozen split contains **1,747 acquisition-pool / 375 validation / 374 test**
structures, with all 15 chemical systems represented in each partition.

## Shared benchmark

The processed benchmark in [`data/processed/`](data/processed/) is included in
the repository. Teammates can use these files directly after cloning, without
downloading the raw datasets or rerunning the audit:

- [`structures.jsonl`](data/processed/structures.jsonl): geometry and provenance
  without energy or force labels (2.48 MiB).
- [`paired_oracle.jsonl`](data/processed/paired_oracle.jsonl): both fidelities'
  energy and force labels for the same 2,496 structures (3.95 MiB). Use this as
  the offline oracle; reveal only acquired labels to the learner.

The commands below are for reproducing the benchmark from the original sources.

## Use the training data

Install `requirements-data.lock.txt`, then run from the project directory:

```python
from training_data import Benchmark, collate_records

benchmark = Benchmark()
pool_geometries = benchmark.geometries()  # No energy or force labels.
oracle = benchmark.make_oracle("run_0", r2scan_cost=5, budget=1000)
assert oracle.cumulative_cost == 600  # 100 paired seed structures.

batch = collate_records(oracle.training_records()[:8])
structure_id, fidelity = oracle.eligible_queries()[0]
oracle.query(structure_id, fidelity)
```

Available acquisition runs are `run_0`, `run_1` and `run_2`; each starts with
100 paired seed structures. Use the same run for every policy in a matched
comparison. PBE costs 1; test r²SCAN costs 2, 5 and 10. Repeated reveals are free;
invalid or over-budget batches reveal nothing. The query history is available
through `state_dict()` and `save_state(path)`; restore it into an oracle created
with `initialize_seed=False` and identical run/cost/budget settings.

NumPy batches contain concatenated atoms, positions and forces; `atom_ptr`
marks structure boundaries and `atom_batch` maps atoms to structures. Cells and
PBC are per structure, as are fidelity indices (PBE=0, r²SCAN=1) and total energies.
Use `energy_mask` (per structure) and `force_mask` (per atom) to exclude missing
labels from losses. No energy offsets or normalization are applied. Build
periodic neighbor graphs in the chosen model framework and obtain forces from
the gradient of the model's total energy.

Pass pool geometries and the oracle to acquisition code. In the experiment
driver, use `validation_records()` for model selection and
`final_test_records()` only after experimental choices are frozen. The oracle
reads only `labels/acquisition_pool.jsonl`; validation and test label stores are
loaded only by their separate evaluation methods. The full paired source remains
available for curation and reproduction.

## Reproduce the audit

Python 3.13 was used for this run. From the project directory:

```bash
UV_CACHE_DIR=/tmp/cs6786-uv-cache uv venv .venv
UV_CACHE_DIR=/tmp/cs6786-uv-cache uv pip install --python .venv/bin/python -r requirements-data.lock.txt
.venv/bin/python scripts/download_data.py
.venv/bin/python scripts/audit_data.py
.venv/bin/python scripts/review_curation.py
.venv/bin/python scripts/prepare_splits.py
.venv/bin/python scripts/prepare_seeds.py
.venv/bin/python scripts/prepare_label_stores.py
.venv/bin/python scripts/check_training_data.py
.venv/bin/python -m unittest discover -s scripts -p 'test_*.py' -v
```

Alternatively, create the environment with `python3 -m venv .venv` and install the
same lock file using its pip. `requirements-data.txt` records direct dependencies;
`requirements-data.lock.txt` records the resolved environment used here.

The downloader uses the Hugging Face CLI, immutable repository commits, and
SHA-256 verification in `data/sources.lock.json`. Public data require no login.
It downloads about **2.9 GB**: two ColabFit parquet datasets plus the original
PBE JSONL release for an independent provenance and label-rounding cross-check.
Raw data are ignored by Git. The processed benchmark, reports, scripts and source
lock are intended to be tracked together. Regenerating the benchmark overwrites
the processed files; review those changes before committing them.

## Generated files and conventions

- `data/processed/structures.jsonl`: unique structures, ordered atomic numbers,
  Cartesian positions, cell, PBC, formula, source ID, parent ID and provenance.
- `data/processed/paired_oracle.jsonl`: the same structures with total energy
  and N×3 forces at both fidelities, plus source property IDs.
- `reports/audit_summary.json`: machine-readable counts and diagnostics.
- `reports/systems.csv`, `reports/parents.csv`: coverage and parent-group sizes.
- `reports/unmatched_records.json`: 158 PBE and 7 r²SCAN records outside the
  paired intersection.
- `reports/excluded_pairs.json`: failures among matched pairs (currently empty).
- `reports/large_force_flags.json`: ten pairs exceeding the diagnostic threshold
  of 20 eV/Å, retained without alteration.
- `data/curation_policy.json`: versioned review thresholds, matching tolerances
  and exclusion/grouping rules.
- `data/processed/curation_groups.json`: parent-to-group map for making splits;
  incorporates both parent identity and the detected geometry matches.
- `reports/curation_summary.json`, `reports/force_curation_review.json`,
  `reports/cross_parent_geometry_matches.json`: reproducible step 1 results.
- `data/processed/split_manifest.json`: frozen geometry-only assignments,
  curation-group mapping, policy/software details and input checksums.
- `data/processed/seed_manifest.json`: three shared initial seed sets.
- `data/processed/labels/` and `data/processed/label_store_manifest.json`:
  checksum-verified acquisition, validation and test label partitions.
- `reports/split_coverage.csv`, `reports/split_summary.json`,
  `reports/seed_summary.json`, `reports/training_data_checks.json`: coverage,
  initialization and data-integration diagnostics.

Coordinates and cells use Å; forces use eV/Å; energies are total eV, without
normalization or elemental offsets. The ColabFit PBE energies agree with the
original release within 5×10⁻⁷ eV, consistent with six-decimal rounding.
Pairing requires normalized source ID **and** structure hash, then explicitly
checks ordered geometry at absolute tolerance 10⁻⁸ Å and zero relative tolerance.
No atom permutation or geometric alignment is silently applied to force arrays.

## Frozen splits and remaining model integration

The approximately 70/15/15 acquisition/validation/test split uses the groups in
`data/processed/curation_groups.json`, keeping each parent's configurations and
all detected cross-parent near matches together. All 15 systems are covered,
with disjoint parent, curation-group and structure IDs. Per-system proportions
are reported in `reports/split_coverage.csv`.
Hf–O has only seven parents, and its largest parent accounts for 43/53 structures;
exact per-system proportions are infeasible. Parent identity does not rule out
similar polymorphs across different parents. The curation screen uses finite
tolerances; its precise scope and remaining limitations are recorded in the
training data plan.

Ordinary split-generator reruns validate the frozen manifest. Changing it requires
`scripts/prepare_splits.py --regenerate`, followed by regeneration of seeds and
label stores; treat that as a new experiment configuration. The optimization
uses counts only and stops within a 2% objective gap; exact optimality is not
claimed. Some system/partition combinations contain a single independent group.

Seed sets, the oracle and framework-independent batches are ready. Fit any
future energy offsets or normalization using currently revealed training labels
only. The remaining model work is to build periodic neighbors, wire the loss
masks and force gradients, and complete a small training run. No model has been
trained and no normalization has been fit.

Full-label diagnostic summaries in the audit support curation, not model tuning.
Fix exclusion and split rules before comparing model performance.
