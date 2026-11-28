# Repository scripts

Run commands from the repository root after installing the local package.

| Script | Purpose |
|---|---|
| `training/train_ensemble.py` | Initial ensemble; `--pilot` runs a tiny CPU check |
| `training/run_active_learning.py` | One of the 22 configured AL tasks; `--list` / `--check` are read-only |
| `training/evaluate.py` | Validation/test evaluation of saved members and ensemble, no retraining |
| `training/plot_active_learning.py` | Validation MAE versus cumulative cost from saved CSVs |

## Original data pipeline

These scripts retain the original course data preparation. Install the `data`
extra with `python -m pip install -e '.[data]'` first. Downloaded raw data are
ignored by Git.

The four inputs in `scripts/data_preparation/configs/` pin source versions and
define curation, split, and initial-seed policies. Prepared datasets remain in
`data/`; moving these configurations does not change existing data or manifests.

```bash
python scripts/data_preparation/download_data.py --help
python scripts/data_preparation/audit_data.py --help
python scripts/data_preparation/review_curation.py --help
python scripts/data_preparation/prepare_splits.py --help
python scripts/data_preparation/prepare_seeds.py --help
python scripts/data_preparation/prepare_label_stores.py --help
python scripts/data_preparation/check_training_data.py
```

Preparation scripts write `data/altan_dataset_original/` and ignored diagnostic reports; the last
command rechecks that original dataset's oracle/cost invariants. They do not
regenerate `altan_dataset_screened`. Both versions and their intended use are
described in `docs/data.md`. Review script options before overwriting a frozen
dataset or report.

The required curation summary is stored with the original dataset. Diagnostic
outputs are created under `reports/` on demand and are not needed for training.
