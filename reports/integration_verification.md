# Course repository integration verification

Verified on 2026-11-28 against MFIP source commit
`545282486eb09caa3b3ba168bed0fecf0e08fa22`.

- All 38 package source/resource files match the independent repository byte for byte.
- 50 package/course integration tests pass; 26 original data tests pass.
- Original frozen data and audit reports remain byte-identical (25 tracked files).
- All 10 screened-export hashes match the screening manifest.
- All seven historical project documents are unchanged relocations.
- All 22 experiment configurations pass dry-run checks and acquire 1,000 new labels.
- A real two-member, two-epoch CPU pilot trains, saves and reloads successfully.
- A restricted-real-data AL smoke run completes two fresh fits, one CFVR + weighted
  LCMD acquisition, a final fit on the acquired label, checkpoint/oracle replay,
  individual-member and ensemble evaluation, and a readable cost/MAE figure.
- All three notebooks execute successfully in their default inspection mode.
- Six CLI help entry points, Python syntax, documentation links and Slurm shell
  syntax pass checks. Git whitespace checks pass.
- Offline wheel build includes MatPES resources/license. Editable installation in
  a temporary environment imports this checkout, not the independent repository.
- The independent MFIP checkout remains clean; its environment and active jobs
  were not modified. No Slurm jobs were submitted for this integration.

The tiny smoke run checks interfaces and persistence, not scientific accuracy.
The full 22 experiments were not repeated as part of repository integration.
Generated checkpoints, executed notebook copies and smoke plots were removed
following review. Future runs recreate their output directories under ignored
`outputs/`; these generated files are not committed.
