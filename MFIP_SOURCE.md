# MFIP source snapshot

The canonical package development repository is https://github.com/dxz222/mfip.
This course repository contains a local copy; collaborators do not need access
to that private repository to install, run, or edit this checkout.

- Source commit: `545282486eb09caa3b3ba168bed0fecf0e08fa22` (2026-11-28).
- Copied unchanged: `src/mfip/`, original package tests under `tests/`.
  `tests/test_course_integration.py` adds course-specific adapter/config checks.
- Package license: MIT, included in `LICENSE`; MatPES reference data retain
  their own license/provenance under `src/mfip/resources/matpes/`.
- Repository-specific adapters, scripts, configs and tutorials are maintained here.
- The active-learning loop credits tab-h's original course PR #2 in its source.

Development continues primarily in the independent MFIP repository. Teammates
may edit this local copy through course-repository PRs. Before importing another
snapshot, compare against this commit and preserve/reconcile course-side edits;
do not overwrite them blindly. Record the new source commit and any local
package patches in this file. Current local package patches: none.

The pre-integration course state remains available in Git at
`d8d5e958dd7903b1dae67f9043c17754a8570760`, including its original scripts,
configurations and notebook. Original frozen data and audit reports remain
in this checkout as well.
