# CS 6786: paired binary-oxide data preparation

The official scope is in `CS 6786 Proposal.pdf`. The initial data audit reproduces
the proposed **2,496 unique PBE/r²SCAN pairs**, covering **365 parent materials**
across all 15 selected oxide systems. See [the audit report](reports/data_audit.md)
and [per-system counts](reports/systems.csv).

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

## Reproduce the audit

Python 3.13 was used for this run. From the project directory:

```bash
UV_CACHE_DIR=/tmp/cs6786-uv-cache uv venv .venv
UV_CACHE_DIR=/tmp/cs6786-uv-cache uv pip install --python .venv/bin/python -r requirements-data.lock.txt
.venv/bin/python scripts/download_data.py
.venv/bin/python scripts/audit_data.py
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

Coordinates and cells use Å; forces use eV/Å; energies are total eV, without
normalization or elemental offsets. The ColabFit PBE energies agree with the
original release within 5×10⁻⁷ eV, consistent with six-decimal rounding.
Pairing requires normalized source ID **and** structure hash, then explicitly
checks ordered geometry at absolute tolerance 10⁻⁸ Å and zero relative tolerance.
No atom permutation or geometric alignment is silently applied to force arrays.

## Next milestone: grouped splits

Construct the approximately 70/15/15 acquisition/validation/test split using
`parent_id`, keeping every parent's configurations together. Check coverage of
all 15 systems, disjoint parent and structure IDs, and report actual proportions.
Hf–O has only seven parents, and its largest parent accounts for 43/53 structures;
exact per-system proportions are infeasible. Parent identity does not rule out
similar polymorphs across different parents, so review structural similarity
when defining the final benchmark protocol.

Then choose approximately 100 paired seed structures per acquisition repetition
from the acquisition pool, using only geometry/provenance for selection. Expose
labels through an oracle that reveals only requested structure–fidelity pairs
and charges their cost. Keep the full oracle file out of learner inputs.
Fit energy offsets and other normalization using currently revealed training
labels only. No split, seed selection or model fitting has been performed yet.

Full-label diagnostic summaries in the audit support curation, not model tuning.
Fix exclusion and split rules before comparing model performance.
