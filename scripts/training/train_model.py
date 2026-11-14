"""Compatibility CLI for the original pilot/seed training commands.

New experiments can use train_ensemble.py with configs/*.yaml instead.
"""

import argparse
from pathlib import Path

from _experiment import run_training


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/nequip019_pilot"))
    parser.add_argument("--run-id", default="run_0", choices=["run_0", "run_1", "run_2"])
    parser.add_argument("--members", type=int, default=3)
    parser.add_argument("--seed", type=int, default=6786)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--features", type=int, default=8)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--cutoff", type=float, default=4.0)
    parser.add_argument("--dtype", default="float64", choices=["float32", "float64"])
    parser.add_argument("--full-seed", action="store_true")
    parser.add_argument("--pilot-structures", type=int, default=4)
    parser.add_argument("--patience", type=int, default=300)
    args = parser.parse_args()
    if args.members < 2:
        parser.error("Need at least two members")
    run_training(
        {
            "output": str(args.output),
            "run_id": args.run_id,
            "mode": "seed" if args.full_seed else "pilot",
            "pilot_structures": args.pilot_structures,
            "member_seeds": list(range(args.seed, args.seed + args.members)),
            "threads": args.threads,
            "model": {
                "num_features": args.features,
                "num_layers": args.layers,
                "cutoff": args.cutoff,
                "invariant_neurons": 16,
                "dtype": args.dtype,
            },
            "training": {
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "learning_rate": args.lr,
                "device": args.device,
                "patience": args.patience if args.full_seed else None,
            },
        }
    )


if __name__ == "__main__":
    main()
