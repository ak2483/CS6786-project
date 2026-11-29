"""Shared repository wiring; reusable algorithms live in mfip."""
from dataclasses import asdict, replace
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

def load_config(path=ROOT / "configs/active_learning.py"):
    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location('_course_config', path)
    settings = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = settings
    spec.loader.exec_module(settings)
    return settings

def prepare_training(settings, *, pilot=False):
    from data.interface import Benchmark
    from mfip import ModelConfig
    from mfip.data.neighbors import NeighborCache
    benchmark = Benchmark(settings.data_root, dataset_name=settings.dataset_name)
    oracle = benchmark.make_oracle(settings.run_id, cost_model=settings.cost_model)
    records = oracle.training_records()
    validation = benchmark.validation_records()
    parameters = dict(settings.model_parameters)
    training = settings.training_config
    if pilot:
        # Four small geometries, both fidelities. No held-out test labels.
        import numpy as np
        grouped = {}
        for row in records:
            grouped.setdefault(row['structure_id'], []).append(row)
        suitable = []
        for sid, pair in grouped.items():
            if len(pair) != 2:
                continue
            if all(all(np.square(np.asarray(r['forces'])[np.asarray(r['atomic_numbers']) == z]).sum() > 1e-12
                       for z in set(r['atomic_numbers'])) for r in pair):
                suitable.append(pair[0])
        ids = {r['structure_id'] for r in sorted(suitable,
               key=lambda r: (r['nsites'], r['structure_id']))[:4]}
        if len(ids) != 4:
            raise ValueError('Pilot needs four seed structures with nonzero force RMS for each type')
        records = [r for r in records if r['structure_id'] in ids]
        parameters.update(species=tuple(sorted({z for r in records for z in r['atomic_numbers']})),
                          num_layers=1, num_features=8, invariant_neurons=8, l_max=0)
        # Use separate validation structures containing only supported elements.
        species = set(parameters['species'])
        validation = [r for r in validation if set(r['atomic_numbers']) <= species][:4]
        training = replace(training, epochs=2, device='cpu', parallel=False,
                           member_seeds=(6786,2473), patience=None, log_every=1)
    unique = {r['structure_id']: r for r in records}
    cache = NeighborCache()
    edges = sum(len(cache.get(r, parameters['cutoff'])[0]) for r in unique.values())
    atoms = sum(r['nsites'] for r in unique.values())
    model = ModelConfig(**parameters, avg_num_neighbors=edges / atoms)
    return benchmark, oracle, records, validation, model, training

def run_training(settings, output, *, pilot=False):
    import torch
    from mfip import train_ensemble
    from mfip.data import fit_normalization
    from mfip.training import evaluate_ensemble
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Choose a fresh output directory: {output}')
    torch.set_num_threads(1)
    benchmark, oracle, records, validation, model, training = prepare_training(settings, pilot=pilot)
    options = training.to_ensemble_kwargs()
    norm = fit_normalization(records, model, **settings.normalization_config.to_kwargs())
    output.mkdir(parents=True)
    saved = dict(model=asdict(model), training=asdict(training), run_id=settings.run_id,
                 dataset_name=settings.dataset_name, data_root=str(settings.data_root),
                 normalization=asdict(settings.normalization_config), pilot=pilot)
    (output/'settings.json').write_text(json.dumps(saved, indent=2))
    (output/'oracle_state.json').write_text(json.dumps(oracle.state_dict(), indent=2))
    ensemble, metadata = train_ensemble(records, model, validation or None,
        normalization=norm, run_dir=output, **options)
    manifest = dict(format='mfip-ensemble-v1', fidelities=['pbe','r2scan'],
                    members=[f'member_{i}/best.pt' for i in range(len(metadata))],
                    seeds=list(training.member_seeds))
    (output/'ensemble.json').write_text(json.dumps(manifest, indent=2))
    if validation:
        (output/'validation_metrics.json').write_text(json.dumps(
            evaluate_ensemble(ensemble, validation), indent=2))
    return output
