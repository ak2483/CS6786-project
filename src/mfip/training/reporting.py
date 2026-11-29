"""Epoch summaries and on-disk outputs for one training run."""

import csv
from pathlib import Path

from ..models.checkpoint import save_member


def prepare_run_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    if any((path / name).exists() for name in ("best.pt", "last.pt")):
        raise FileExistsError(f"Checkpoint already exists in {path}. Choose a new run directory.")
    # Reserve the CSV before training, including when another process starts the same run.
    (path / "metrics.csv").touch(exist_ok=False)
    return path


def report_epoch(row, run_dir, log_every, selection, monitor):
    epoch = row["epoch"]
    if run_dir is not None:
        values = {"epoch": epoch, "learning_rate": row["learning_rate"]}
        for split in ("training", "validation"):
            for name, value in row.get(split, {}).items():
                values[f"{split}_{name}"] = value
        with (run_dir / "metrics.csv").open("a", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=values)
            if epoch == 0:
                writer.writeheader()
            writer.writerow(values)

    if log_every and epoch % log_every == 0:
        fields = [f"Epoch {epoch}", f"lr {row['learning_rate']:.3g}",
                  f"train loss {row['training']['loss']:.5g}"]
        if "validation" in row:
            fields.append(f"val loss {row['validation']['loss']:.5g}")
        if monitor != "loss":
            fields.append(f"{selection} {monitor} {row[selection][monitor]:.5g}")
        print(" | ".join(fields), flush=True)


def save_checkpoint(model, destination, metadata, training_state=None):
    # Readers see either the previous complete checkpoint or the new one.
    temporary = destination.with_suffix(".pt.tmp")
    try:
        save_member(model, temporary, metadata, training_state=training_state)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
