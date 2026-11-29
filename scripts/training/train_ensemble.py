"""Train an initial ensemble, or a tiny CPU pilot, in a fresh directory."""
import argparse
from pathlib import Path
from _experiment import ROOT, load_config, run_training

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/active_learning.py')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--pilot', action='store_true', help='Two epochs, two small CPU members')
    args = parser.parse_args()
    print(run_training(load_config(args.config), args.output, pilot=args.pilot))

if __name__ == '__main__':
    main()
