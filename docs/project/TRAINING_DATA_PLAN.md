> Historical plan. Diagnostic reports are now generated locally and ignored by Git.

# Training data preparation plan

## Teammate handoff

**Data preparation is complete.** The frozen split, three seed runs, label stores,
oracle and NumPy batch adapter are ready. Start with the
[README usage example](README.md#use-the-training-data) and use `Benchmark` in
`data/interface.py` to access them.

**Next:** connect the chosen model, build periodic neighbor graphs, then train on
a small revealed batch and check that predicted forces equal negative energy gradients.
Keep validation and test labels out of acquisition; use test labels only after
model and policy choices are frozen.

Starting point: 2,496 audited paired structures across 365 parent materials and
15 oxide systems. Preserve the original processed benchmark and record curation
decisions before comparing model performance.

## Plan

1. **Finalize curation rules — complete.** Review the ten large-force cases;
   check for near-duplicate periodic geometries across parent IDs. Record any
   exclusions and additional grouping constraints before making splits.
2. **Freeze evaluation splits — complete.** Aim for 70/15/15 acquisition pool,
   validation and test; keep parents, related geometries and both fidelities
   together. Report actual system coverage and proportions, especially Hf–O.
3. **Choose initial seeds — complete.** Create three reproducible sets of about
   100 paired acquisition-pool structures, covering systems and diverse parents
   using geometry/provenance only. Share each seed set across acquisition policies.
4. **Implement the label oracle — complete.** Reveal energy and all forces for a
   requested structure–fidelity pair; record reveals and charge costs. Keep
   validation/test labels outside acquisition.
5. **Build the training adapter — complete for the agreed framework-independent
   interface.** Preserve atom ordering, periodic geometry, fidelity and label
   masks. Keep raw units; any future offsets/scales use revealed training labels.
6. **Check integration — data checks complete; model training pending.** Batching,
   force ordering, missing-label masks and oracle replay are verified. Connect
   the chosen model and run a small training/force-gradient check next.

## Concise work notes

- **2026-10-29 — step 1:** Retain all **2,496 pairs** with original labels;
  **zero exclusions**. The ten force flags span five parents. Finite labels,
  force agreement and periodic contacts provide no evidence of source corruption.
  Large forces alone do not justify deleting off-equilibrium configurations.

| Parent | Flagged structures | Largest force across fidelities (eV/Å) | Shortest contact (Å) |
| --- | ---: | ---: | ---: |
| mp-1094135 (Li–O) | 1 | 167.78 | 0.807 (O–O) |
| mp-1181291 (Ge–O) | 5 | 34.42 | 1.000 (O–O) |
| mp-1217105 (Ti–O) | 1 | 23.67 | 1.065 (O–O) |
| mp-936187 (Si–O) | 2 | 38.65 | 1.248 (Si–O) |
| mp-1398433 (Si–O) | 1 | 80.90 | 1.100 (Si–O) |

- Across the ten flags, cross-fidelity force cosine similarity is **0.9966–1.0000**;
  net-force norms are below **10⁻⁷ eV/Å**. Compressed contacts are consistent
  with strong repulsion; this is an interpretation, not independent verification
  of SCF convergence. The stored metadata does not establish SCF convergence.
- Checked minimum periodic contacts for all structures, including self-images:
  minimum **0.807 Å**, none below the **0.5 Å review-only** threshold. This is
  a gross-overlap screen, not a chemistry-dependent validity test.
- **Geometry screen:** 45,531 same-composition cross-parent pairs; 2,495 matcher
  candidates after a ≤2% volume/atom filter. This includes 95 pairs with
  noninteger cell-size ratios, checked through common-supercell enumeration.
  Found **seven near-match pairs**, joining **14 parents into seven components**.
  There are now **358 indivisible split groups**. Keep every member of each
  connected parent component in the same split; retain the individual records.
- Matched parent pairs: Si–O `mp-10851`/`mp-6922`, `mp-6930`/`mp-7000`,
  `mp-6945`/`mp-7029`; Ti–O `mp-636827`/`mp-655656`; Sn–O
  `mp-1065811`/`mp-999142`; Ge–O `mp-223`/`mp-733`; Na–O
  `mp-1119338`/`mp-1974948`. None match the much tighter diagnostic tolerance.
- Matching uses pymatgen **2026.10.24** (core **2026.10.16**), species-aware
  periodic alignment, exact primitive reduction (10⁻⁵ Å), no volume scaling,
  length tolerance **1%**, angle tolerance **1°**, and site tolerance **0.03 ×
  (V/N)^(1/3)**. Both directional fits must pass. Atom permutations, translations,
  rotations, basis changes and integer supercell relations are supported.
  See [pymatgen matcher documentation](https://pymatgen.org/pymatgen.core.html#pymatgen.core.structure_matcher.StructureMatcher).
- **Scope:** Common-supercell enumeration is bounded to the least-common-multiple
  atom count (at most 90 atoms for the 95 noninteger-ratio candidates); larger
  common cells are not searched. Structures outside the stated volume and fit
  tolerances may still be related. These groups are leakage precautions, not
  proof of universal structural independence.
- Rules: [`scripts/data_preparation/configs/curation_policy.json`](../../scripts/data_preparation/configs/curation_policy.json). Split input:
  [`data/altan_dataset_original/curation_groups.json`](../../data/altan_dataset_original/curation_groups.json).
  Detailed diagnostics: [`data/altan_dataset_original/curation_summary.json`](../../data/altan_dataset_original/curation_summary.json),
  `reports/force_curation_review.json` (generated locally),
  `reports/cross_parent_geometry_matches.json` (generated locally).
- Reproduce: `.venv/bin/python scripts/review_curation.py`. **13 tests pass**,
  including periodic contacts, permuted/translated structures, supercells,
  displaced/species-mismatched structures and transitive parent grouping.
  Curation checkpoint: **`6130e48`**. The original benchmark remains unchanged.

### Split and training interface notes

- **2026-10-29 — steps 2–5:** Frozen split and seed manifests, partitioned label
  stores, cost-aware oracle and NumPy batch adapter are ready. The user selected
  framework-independent loaders while the model implementation is undecided.

| Partition | Structures | Fraction | Curation groups | Parents |
| --- | ---: | ---: | ---: | ---: |
| Acquisition pool | 1,747 | 69.992% | 195 | 196 |
| Validation | 375 | 15.024% | 78 | 81 |
| Test | 374 | 14.984% | 85 | 88 |

- All **15 systems appear in every split**. Parent, curation-group and structure
  overlaps are zero; a structure's two fidelities always share its partition.
  Split generation reads geometry/provenance only. The seeded, group-constrained
  count-balancing optimization achieved a **0.761% objective gap** against a
  2% stopping target; exact optimality is not claimed. Global structure counts
  are hard constraints. The saved manifest is authoritative; regeneration is
  explicit, and ordinary reruns validate it without changing assignments.
- Group integrity takes priority over per-system fractions: Hf–O is **43/4/6**,
  Ca–O **69/36/9**, and Zn–O **109/18/35**. Hf–O's pool has one parent;
  Ca–O/Ga–O validation and In–O/Zn–O test each have one independent group.
  Report these limits alongside per-system errors. Full counts:
  `reports/split_coverage.csv` (generated locally).
- Initial runs **`run_0`/`run_1`/`run_2`**, random seeds **6786/6787/6788**:
  each contains **100 paired structures**, all 15 systems and **85 curation
  groups**. Within-system sampling uses distinct groups before reusing one.
  These are repeated acquisition initializations on the same frozen evaluation
  split; policies share the same initialization within each run.
- A seed reveals **200 structure–fidelity labels**. With PBE cost 1 and r²SCAN
  cost 2/5/10, initial costs are **300/600/1,100**. Include that seed cost in every
  policy's budget; r²SCAN-only refers to subsequent acquisitions.
- `data/interface.py` loads only the acquisition label partition for its oracle.
  Held-out queries are rejected, batches reveal atomically, repeat queries are
  free, and the serialized ledger supports verified replay. Validation and final
  test references have separate driver methods. Partitioned labels exactly
  reproduce the canonical paired source; original geometry/labels are unchanged.
- NumPy batches retain ordered species, Cartesian positions, cell, PBC, atom
  offsets, fidelity indices (**PBE=0, r²SCAN=1**), total energies and forces.
  Missing labels have false masks and zero placeholders; never include those
  placeholders in the loss. No normalization or elemental offsets have been fit.
- **26 tests** and **nine end-to-end run/cost scenarios** pass, including
  held-out isolation, seed selection, exact label partitioning, budget accounting,
  state replay, force ordering and missing-label masks. See
  `reports/training_data_checks.json` (generated locally).
  These checks do not train or validate an interatomic potential.
- **Next:** select the model and periodic neighbor cutoff, connect the batch
  adapter, then overfit a small revealed subset and verify forces from energy
  gradients before launching the ensemble or acquisition experiments.
