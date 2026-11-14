"""Train a seed ensemble or small pilot from an experiment YAML configuration."""

import argparse

from _experiment import ROOT, load_config, run_training


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs/seed_training.yaml"))
    parser.add_argument("--output", help="Override the run output directory")
    parser.add_argument("--epochs", type=int, help="Override the epoch budget")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.output:
        config["output"] = args.output
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs
    run_training(config)


if __name__ == "__main__":
    main()
