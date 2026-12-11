"""Evaluate saved models only; do not retrain or use test errors for selection."""
import argparse
import csv
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'scripts/training')]


def main():
    import torch
    from evaluate import evaluate_run
    parser = argparse.ArgumentParser()
    parser.add_argument('policies', nargs='+')
    args = parser.parse_args()
    torch.set_num_threads(1)
    destination = Path(__file__).resolve().parent
    for name in args.policies:
        output = destination/f'{name}_test.csv'
        if output.exists():
            raise FileExistsError(output)
        started = time.perf_counter()
        print(f'Evaluating {name}, all six rounds, test split',flush=True)
        rows = evaluate_run(
            ROOT/'outputs/active_learning/ratio3_forces_20261207/k200_r5'/name,
            split='test', device='cuda', all_rounds=True)
        with output.open('x',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(json.dumps(dict(policy=name,seconds=time.perf_counter()-started,
            ensemble=next(r for r in rows if r['round']==5 and r['prediction']=='ensemble'))),flush=True)


if __name__ == '__main__':
    main()
