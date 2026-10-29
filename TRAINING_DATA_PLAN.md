# Training data preparation plan

Starting point: 2,496 audited paired structures across 365 parent materials and
15 oxide systems. Preserve the original processed benchmark and record curation
decisions before comparing model performance.

## Plan

1. **Finalize curation rules — complete.** Review the ten large-force cases;
   check for near-duplicate periodic geometries across parent IDs. Record any
   exclusions and additional grouping constraints before making splits.
2. **Freeze evaluation splits — pending.** Aim for 70/15/15 acquisition pool,
   validation and test; keep parents, related geometries and both fidelities
   together. Report actual system coverage and proportions, especially Hf–O.
3. **Choose initial seeds — pending.** Create three reproducible sets of about
   100 paired acquisition-pool structures, covering systems and diverse parents
   using geometry/provenance only. Share each seed set across acquisition policies.
4. **Implement the label oracle — pending.** Reveal energy and all forces for a
   requested structure–fidelity pair; record reveals and charge costs. Keep
   validation/test labels outside acquisition.
5. **Build the training adapter — pending.** Agree on the interface with the
   model teammate; preserve atom ordering, periodic geometry, fidelity and label
   masks. Fit offsets/scales only from currently revealed training labels.
6. **Check integration — pending.** Verify batching, force ordering, masked
   labels and a small training run before launching full experiments.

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
- Rules: [`data/curation_policy.json`](data/curation_policy.json). Split input:
  [`data/processed/curation_groups.json`](data/processed/curation_groups.json).
  Detailed diagnostics: [`reports/curation_summary.json`](reports/curation_summary.json),
  [`reports/force_curation_review.json`](reports/force_curation_review.json),
  [`reports/cross_parent_geometry_matches.json`](reports/cross_parent_geometry_matches.json).
- Reproduce: `.venv/bin/python scripts/review_curation.py`. **13 tests pass**,
  including periodic contacts, permuted/translated structures, supercells,
  displaced/species-mismatched structures and transitive parent grouping.
  Next: step 2; no splits or normalization have been created.
