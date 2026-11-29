"""Plot validation MAE against the cost of labels used for each fit."""
import argparse
from pathlib import Path

def plot_runs(runs, fidelity='r2scan'):
    import pandas as pd
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11,4), constrained_layout=True)
    for run in map(Path, runs):
        rows = pd.read_csv(run/'metrics.csv').sort_values('round')
        for axis, metric, title, unit in zip(axes,
                [f'{fidelity}_energy_eV_atom_mae', f'{fidelity}_force_eV_A_mae'],
                ['Energy','Forces'], ['eV/atom','eV/Å']):
            axis.plot(rows.cumulative_cost, rows[metric], 'o-', label=run.name)
            axis.set(xlabel='Cumulative labeling cost (arb. units)', ylabel=f'MAE ({unit})', title=title)
            axis.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle(f'{fidelity} validation · ensemble mean · single run per strategy')
    return fig

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--fidelity', choices=['pbe','r2scan'], default='r2scan')
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plot_runs(args.runs,args.fidelity).savefig(args.output, dpi=180)

if __name__ == '__main__':
    main()
