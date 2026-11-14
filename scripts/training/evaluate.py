"""Evaluate a saved ensemble; validation by default, final test only when requested."""

import argparse
import json
from pathlib import Path

from _experiment import ROOT, Benchmark, torch

from mfip import Ensemble
from mfip.training import evaluate_ensemble


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data-root", default=ROOT, type=Path)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch-size", default=8, type=int)
    parser.add_argument("--threads", default=2, type=int)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1:
        parser.error("Batch size and thread count must be positive")
    if args.output.exists():
        parser.error("Output already exists; choose a new metrics filename")
    torch.set_num_threads(args.threads)
    benchmark = Benchmark(args.data_root)
    records = (
        benchmark.validation_records()
        if args.split == "validation"
        else benchmark.final_test_records()
    )
    ensemble = Ensemble.load(args.checkpoint, device=args.device)
    result = {
        "split": args.split,
        "checkpoint": str(args.checkpoint.resolve()),
        "data_root": str(args.data_root.resolve()),
        "records": len(records),
        "prediction": "ensemble mean",
        "metrics": evaluate_ensemble(ensemble, records, args.batch_size),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
