# Script entry points

- `data/`: teammate data download, audit, curation, split/seed, label-store tools,
  and their tests. Root resolution was adjusted for this extra directory level;
  data-processing algorithms are unchanged.
- `training/`: added model/ensemble training, evaluation, and benchmark wiring.
- `slurm/`: added Expanse submission scripts.

The model library is in `src/mfip/`; benchmark data remain in `data/`.
The original root README and training data plan are preserved as supplied;
replace their `scripts/<data-tool>.py` paths with `scripts/data/<data-tool>.py`.
Start with [README_model.md](../README_model.md).
