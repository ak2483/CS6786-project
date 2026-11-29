"""Evaluate a saved ensemble or every completed round; never retrain."""
import argparse
import csv
import json
from pathlib import Path
from _experiment import ROOT

class MemberPrediction:
    """Prediction protocol for evaluating one member without fake covariance."""
    def __init__(self, model):
        self.model = model

    def predict(self, records, batch_size=8, compute_forces=True):
        import numpy as np
        from mfip.data import prepare_batch
        from mfip.data.neighbors import NeighborCache
        model = self.model
        model.eval()
        cache = NeighborCache()
        energies, forces = [], []
        for start in range(0, len(records), batch_size):
            batch = prepare_batch(records[start:start+batch_size], model.config,
                                  next(model.parameters()).device, neighbor_cache=cache)
            pred = model(batch['graph'], compute_forces=compute_forces)
            energies.append(pred['energy'].detach().cpu().numpy())
            if compute_forces:
                forces.append(pred['forces'].detach().cpu().numpy())
        result = {'energy_mean': np.concatenate(energies)}
        if compute_forces: result['forces_mean'] = np.concatenate(forces)
        return result

def evaluate_run(run, *, dataset='altan_dataset_screened', data_root=ROOT,
                 split='validation', device='cpu', batch_size=8, all_rounds=False):
    from mfip import load_run
    from mfip.training import evaluate_ensemble
    from data.interface import Benchmark
    benchmark = Benchmark(data_root, dataset_name=dataset)
    records = benchmark.validation_records() if split == 'validation' else benchmark.final_test_records()
    run = Path(run)
    directories = sorted(run.glob('round_*'), key=lambda p: int(p.name.split('_')[1])) if all_rounds else [run]
    results = []
    for directory in directories:
        if not (directory/'ensemble.json').is_file():
            raise FileNotFoundError(f'No completed ensemble: {directory}')
        loaded = load_run(directory, device=device)
        saved_dataset = loaded.settings.get('dataset_name')
        if saved_dataset is not None and saved_dataset != dataset:
            raise ValueError('Requested evaluation dataset differs from the training dataset')
        # The oracle context includes hashes, preventing accidental cross-version evaluation.
        if loaded.oracle_state:
            loaded.restore_oracle(benchmark.make_oracle)
        state = json.loads((directory/'state.json').read_text()) if (directory/'state.json').exists() else {}
        for member, ensemble in [('ensemble',loaded.ensemble)] + [
                (f'member_{i}', MemberPrediction(model)) for i, model in enumerate(loaded.ensemble.members)]:
            metrics = evaluate_ensemble(ensemble, records, batch_size)
            results.append(dict(round=state.get('round',0), prediction=member, split=split,
                cumulative_cost=state.get('cumulative_cost',None),
                **{f'{key}_{stat}': value for key, values in metrics.items() for stat,value in values.items()}))
    if not results:
        raise ValueError('No rounds found')
    return results

def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--all-rounds', action='store_true')
    parser.add_argument('--dataset', choices=['altan_dataset_original','altan_dataset_screened'], default='altan_dataset_screened')
    parser.add_argument('--data-root', type=Path, default=ROOT)
    parser.add_argument('--split', choices=['validation','test'], default='validation')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists(): parser.error('Output already exists; choose a new file')
    torch.set_num_threads(1)
    rows = evaluate_run(args.run, dataset=args.dataset, data_root=args.data_root, split=args.split,
                        device=args.device, batch_size=args.batch_size, all_rounds=args.all_rounds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    print(args.output)

if __name__ == '__main__':
    main()
