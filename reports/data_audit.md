# MatPES 2025.2 binary-oxide audit

Validated **2,496 paired structures** across **365 parent materials**.
Proposal count reproduced: **True**. Excluded matched pairs: 0.

| System | PBE | r2SCAN | Valid pairs | Parents | Formulas | Atoms | Largest parent |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Li-O | 218 | 217 | 217 | 18 | 5 | 2–162 | 65 |
| Na-O | 135 | 125 | 125 | 20 | 7 | 2–36 | 34 |
| K-O | 113 | 112 | 111 | 21 | 4 | 3–24 | 32 |
| Mg-O | 169 | 162 | 161 | 15 | 2 | 2–16 | 46 |
| Ca-O | 120 | 114 | 114 | 11 | 3 | 2–22 | 62 |
| Al-O | 298 | 285 | 284 | 33 | 6 | 2–20 | 104 |
| Si-O | 469 | 402 | 402 | 83 | 8 | 3–36 | 158 |
| Ti-O | 363 | 343 | 341 | 65 | 19 | 2–36 | 55 |
| Zr-O | 110 | 105 | 105 | 21 | 6 | 2–36 | 37 |
| Hf-O | 55 | 53 | 53 | 7 | 1 | 3–36 | 43 |
| Zn-O | 165 | 163 | 162 | 13 | 2 | 2–18 | 88 |
| Ga-O | 54 | 51 | 51 | 10 | 6 | 4–128 | 19 |
| In-O | 54 | 51 | 51 | 8 | 4 | 4–20 | 26 |
| Sn-O | 227 | 219 | 218 | 27 | 7 | 2–36 | 61 |
| Ge-O | 104 | 101 | 101 | 13 | 6 | 4–32 | 70 |

## Checks and interpretation

Sources are pinned by commit, byte count and SHA-256 in `data/sources.lock.json`.
Pairs require equal normalized source IDs and structure hashes; ordered species, cell, Cartesian positions and periodicity are checked independently.
Both fidelity labels must contain finite total energies and N×3 forces, with matching full provenance.
All 2,654 selected PBE records additionally match original MatPES provenance, geometry, forces and energies within the documented rounding tolerance.
Unmatched selected records: PBE=158, r2SCAN=7. These are inventoried, not silently added to the paired benchmark.
Duplicate/conflicting-record counts refer to the selected chemical subset, not the complete source datasets.
Large-force diagnostic: 10 pairs exceed 20 eV/Å in at least one fidelity. This is a review flag; no force-magnitude exclusions were applied.
The source schema specifies total energy in eV, force in eV/Å and Cartesian coordinates in Å: https://colabfit.org/docs/configuration_schema.

## Split readiness

Group by explicit `parent_id` (`provenance.original_mp_id`), keeping every configuration and both fidelities together.
Parent identity is verified provenance; distinct parent IDs are not proof of structural independence. Audit similar polymorphs and near-duplicate geometries when freezing the evaluation protocol.
Parent counts and largest-group sizes above establish basic feasibility; actual 70/15/15 coverage and proportions still require constructing and validating a grouped split.
Hf–O is particularly imbalanced: one parent contains 43 of 53 structures (81%). Exact per-system 70/15/15 proportions are therefore impossible without splitting that parent. Preserve parent integrity and report the achieved proportions.
No splits or initial seeds have been created, no normalization has been fitted, and no labels have been exposed through a learner API.

## Outputs

`data/processed/structures.jsonl` contains geometry and provenance without labels.
`data/processed/paired_oracle.jsonl` contains both fidelities and is the offline label store. Do not pass it directly to an active-learning learner.
`reports/` contains per-system and per-parent inventories, unmatched records, exclusions, large-force flags and numeric summaries.
Full-label descriptive summaries are curation diagnostics, not model-selection results. Freeze split rules before comparing model performance.
