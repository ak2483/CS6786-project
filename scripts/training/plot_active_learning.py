"""Aggregate active-learning reports and plot validation MAE versus cost."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


def load_experiments(root):
    root = Path(root)
    rows = []
    for report_path in sorted(root.glob("**/active_learning_report.json")):
        report = json.loads(report_path.read_text())
        config = report["config"]
        summary_path = report_path.parent / "experiment_summary.json"
        summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
        policy = config.get("policy", summary.get("policy", "unknown"))
        r2scan_cost = summary.get("r2scan_cost")
        acquisition_seed = config.get("acquisition_seed", summary.get("acquisition_seed"))
        run_id = summary.get("run_id")
        for row in report["rounds"]:
            metrics = row["validation_metrics"]
            rows.append({
                "policy": policy,
                "r2scan_cost": r2scan_cost,
                "acquisition_seed": acquisition_seed,
                "run_id": run_id,
                "round": row["round"],
                "cost": row["cumulative_cost"],
                "training_records": row["training_record_count"],
                **{key: value["mae"] for key, value in metrics.items()},
            })
    return rows


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["policy"], row["r2scan_cost"], row["round"])].append(row)
    metrics = [
        "pbe_energy_meV_atom", "r2scan_energy_meV_atom",
        "pbe_force_eV_A", "r2scan_force_eV_A",
    ]
    result = []
    for (policy, r2scan_cost, round_index), group in sorted(groups.items(), key=lambda item: item[0]):
        costs = np.array([row["cost"] for row in group], dtype=float)
        entry = {
            "policy": policy,
            "r2scan_cost": r2scan_cost,
            "round": round_index,
            "cost_mean": float(costs.mean()),
            "run_count": len(group),
        }
        for metric in metrics:
            values = np.array([row[metric] for row in group], dtype=float)
            entry[metric + "_mean"] = float(values.mean())
            entry[metric + "_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        result.append(entry)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    rows = load_experiments(args.input)
    if not rows:
        raise FileNotFoundError("No active_learning_report.json files found")
    summary = aggregate(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "learning_curve_summary.json").write_text(
        json.dumps({"runs": rows, "aggregate": summary}, indent=2) + "\n"
    )

    for r2scan_cost in sorted({row["r2scan_cost"] for row in summary if row["r2scan_cost"] is not None}):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
        for policy in sorted({row["policy"] for row in summary}):
            subset = [row for row in summary if row["policy"] == policy and row["r2scan_cost"] == r2scan_cost]
            if not subset:
                continue
            costs = np.array([row["cost_mean"] for row in subset])
            for ax, metric, title in (
                (axes[0], "r2scan_energy_meV_atom", "r2SCAN energy MAE"),
                (axes[1], "r2scan_force_eV_A", "r2SCAN force MAE"),
            ):
                mean = np.array([row[metric + "_mean"] for row in subset])
                std = np.array([row[metric + "_std"] for row in subset])
                ax.plot(costs, mean, marker="o", label=policy)
                ax.fill_between(costs, mean - std, mean + std, alpha=0.15)
                ax.set(title=title, xlabel="Cumulative cost", ylabel="MAE")
        axes[0].legend(frameon=False)
        fig.suptitle(f"r2SCAN cost = {r2scan_cost:g}")
        fig.savefig(args.output / f"learning_curves_cost-{r2scan_cost:g}.png", dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    main()
