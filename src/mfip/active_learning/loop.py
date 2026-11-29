"""Fixed-size retrospective active learning using the current MFIP interfaces.

The train/evaluate/query ordering follows CS6786-project PR #2 (tab-h).
Models are initialized from scratch each round; validation labels never enter
normalization or selection. No budget stopping, warm start, or automatic resume.
"""
from dataclasses import asdict
import csv
import json
from pathlib import Path

import numpy as np

from ..data import fit_normalization
from ..data.records import FIDELITIES
from ..models.ensemble import Ensemble
from ..training import train_ensemble, evaluate_ensemble
from .acquisition import _GEOMETRY_KEYS, select_top_k
from .config import ActiveLearningConfig
from .lcmd import select_lcmd
from .random_sampling import select_random
from .variance import predict_variances, score_predictive_variance
from .variance_reduction import score_cross_fidelity_variance_reduction


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def _save_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, default=_json_value, indent=2,
                                    allow_nan=False) + '\n')
    temporary.replace(path)


def _save_csv(path, rows, fieldnames=None):
    rows = list(rows)
    keys = fieldnames or list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _save_state(directory, row, oracle_state, training_queries, report):
    # Selected rows live in a readable CSV; everything needed for replay and
    # inspection lives in one state file. Training queries describe this fit,
    # whereas oracle_state may also include labels acquired after the fit.
    _save_json(directory / 'state.json', {
        **{key: value for key, value in row.items() if key != 'selected_queries'},
        'training_queries': training_queries,
        'oracle_state': oracle_state,
        'experiment': {key: value for key, value in report.items() if key != 'rounds'},
    })


def _save_report(root, report):
    rows = []
    for item in report['rounds']:
        row = {key: item[key] for key in (
            'round', 'training_record_count', 'training_structure_count', 'cumulative_cost')}
        for quantity, metrics in item['validation'].items():
            row.update({f'{quantity}_{key}': value for key, value in metrics.items()})
        rows.append(row)
    _save_csv(root / 'metrics.csv', rows, list(dict.fromkeys(
        key for row in rows for key in row)) or
        ['round', 'training_record_count', 'training_structure_count', 'cumulative_cost'])


def load_active_learning_report(run_dir):
    """Read per-round states and selected-query tables without loading models."""
    root = Path(run_dir)
    if not (root / 'config.json').is_file():
        raise FileNotFoundError(f'No active-learning configuration in {root}')
    report = {'status': 'running', 'rounds': []}
    for path in sorted(root.glob('round_*/state.json'),
                       key=lambda p: int(p.parent.name.split('_')[-1])):
        row = json.loads(path.read_text())
        report.update(row.pop('experiment'))
        row.pop('oracle_state')
        row.pop('training_queries')
        selected = []
        csv_path = path.parent / 'selected_queries.csv'
        if csv_path.is_file():
            with csv_path.open(newline='', encoding='utf-8') as stream:
                for query in csv.DictReader(stream):
                    for key in ('cost', 'score', 'utility'):
                        query[key] = float(query[key]) if query[key] else None
                    selected.append(query)
        row['selected_queries'] = selected
        if row.get('validation') is not None:
            report['rounds'].append(row)
    return report


def _select(ensemble, geometries, records, eligible, oracle, selection, inference,
            round_index, directory):
    """Use the same acquisition and geometric batch rules as notebook 02."""
    directory = directory / 'predictions'
    directory.mkdir(exist_ok=True)
    if selection.method == 'random':
        # A reproducible, separate random stream for every acquisition round.
        seed = int(np.random.SeedSequence([selection.seed, round_index]).generate_state(1)[0])
        queries = select_random(eligible, selection.k,
                                fidelity=selection.random_fidelity, seed=seed)
        return queries, {}, {'random_seed': seed}

    summary = predict_variances(ensemble, geometries,
                                batch_size=inference.prediction_batch_size)
    np.savez_compressed(directory / 'pool_variances.npz', **summary)
    scorer = (score_predictive_variance if selection.method == 'predictive_variance'
              else score_cross_fidelity_variance_reduction)
    options = ({'hf_fidelity': selection.hf_fidelity}
               if selection.method == 'cross_fidelity_variance_reduction' else {})
    scores = scorer(summary, geometries, eligible,
                    target_quantity=selection.target_quantity,
                    cost_model=oracle.cost_model, **options)
    _save_csv(directory / 'acquisition_scores.csv', [asdict(item) for item in scores])
    details = {}
    if selection.batch_method == 'independent':
        selected = select_top_k(scores, selection.k, unique_structures=True)
    else:
        rows = {row['structure_id']: row for row in [*records, *geometries]}
        rows = [{key: rows[sid][key] for key in _GEOMETRY_KEYS} for sid in sorted(rows)]
        embedding = ensemble.extract_embeddings(rows, batch_size=inference.embedding_batch_size)
        np.savez_compressed(directory / 'backbone_embeddings.npz', **embedding)
        index = {sid: i for i, sid in enumerate(embedding['structure_ids'])}

        def subset(ids):
            return {'structure_ids': np.asarray(ids, dtype=str),
                    'embeddings': embedding['embeddings'][[index[sid] for sid in ids]]}

        selected, trace = select_lcmd(
            scores, selection.k,
            pool_embeddings=subset([row['structure_id'] for row in geometries]),
            training_embeddings=(subset(sorted({row['structure_id'] for row in records}))
                                 if selection.lcmd_center_mode == 'training_and_batch' else None),
            weight_clusters=selection.weight_clusters,
            weight_points=selection.weight_points, return_trace=True)
        details['lcmd_center_mode'] = selection.lcmd_center_mode
        details['trace'] = trace
    return [item.query for item in selected], {item.query: item for item in selected}, details


def run_active_learning(oracle, validation_records, *, model_config,
                        normalization_config, training_config, inference_config,
                        selection_config, run_dir, loop_config=None):
    """Train on cumulative revealed labels, evaluate, and acquire K new structures.

    ``rounds`` acquisitions produce ``rounds + 1`` fresh ensemble fits. Each
    batch has exactly SelectionConfig.k distinct structures and one fidelity
    each; a later round may upgrade an already observed structure. If fewer
    than K eligible structures remain, stop without querying a partial batch.
    Random fidelity restrictions apply before this exhaustion check.

    The oracle must have no finite budget. Cost weighting uses its cost_model;
    accounting uses query_batch/state_dict. Initial label costs are retained.
    Output directories must be new. Files survive interruption, but this API
    does not resume an interrupted run. Parallel GPU training retains the
    existing train_ensemble execution rules (main guard in standalone scripts).

    Normalization is recomputed from revealed training records each round.
    ModelConfig, including avg_num_neighbors, stays explicitly caller supplied.
    Validation evaluates saved best checkpoints, not last/raw training weights.
    Returns a JSON-compatible report; models can be reloaded from round folders.
    """
    loop_config = loop_config or ActiveLearningConfig()
    if selection_config.k < 1:
        raise ValueError('Active learning requires k >= 1')
    validation_records = list(validation_records)
    if not validation_records:
        raise ValueError('Provide a fixed, nonempty validation set')
    initial_state = oracle.state_dict()
    if initial_state.get('budget') is not None:
        raise ValueError('Fixed-K learning requires an oracle with budget=None')
    initial_records = list(oracle.training_records())
    if not initial_records:
        raise ValueError('Initialize the oracle with training labels first')
    geometries = [{key: row[key] for key in _GEOMETRY_KEYS} for row in oracle.geometries()]
    ids = {row['structure_id'] for row in geometries}
    if len(ids) != len(geometries):
        raise ValueError('Duplicate pool structure IDs')
    train_ids = {row['structure_id'] for row in initial_records}
    if (ids | train_ids) & {row['structure_id'] for row in validation_records}:
        raise ValueError('Validation structures must be separate from the training/acquisition pool')
    training_options = training_config.to_ensemble_kwargs()
    inference_device = inference_config.resolved_device()
    root = Path(run_dir)
    root.mkdir(parents=True, exist_ok=False)
    _save_json(root / 'config.json', {
        'run_id': initial_state.get('context', {}).get('run_id'),
        'model': asdict(model_config), 'normalization': asdict(normalization_config),
        'training': asdict(training_config), 'inference': asdict(inference_config),
        'selection': asdict(selection_config), 'loop': asdict(loop_config),
        'cost_model': oracle.cost_model.to_dict(),
        'resolved_training_device': training_options['device'],
        'resolved_inference_device': inference_device,
        'validation_queries': [[r['structure_id'], r['fidelity']] for r in validation_records],
    })
    report = {'status': 'running', 'rounds': []}
    _save_report(root, report)
    row = None
    directory = None
    try:
        for round_index in range(loop_config.rounds + 1):
            directory = root / f'round_{round_index}'
            directory.mkdir()
            records = list(oracle.training_records())
            state = oracle.state_dict()
            # This state is replaced after a successful query batch. Until then
            # it is the last recoverable state, including when training fails.
            saved_oracle = state
            training_queries = [[r['structure_id'], r['fidelity']] for r in records]
            row = {'round': round_index, 'stage': 'training',
                   'training_record_count': len(records),
                   'training_structure_count': len({r['structure_id'] for r in records}),
                   'cumulative_cost': state['cumulative_cost'], 'validation': None,
                   'selected_queries': []}
            _save_state(directory, row, saved_oracle, training_queries, report)
            norm = fit_normalization(records, model_config, **normalization_config.to_kwargs())
            row['normalization'] = norm
            _save_state(directory, row, saved_oracle, training_queries, report)
            print(f'Round {round_index}/{loop_config.rounds} | '
                  f'{len(records)} labels | cost {state["cumulative_cost"]:.6g}', flush=True)
            # No previous weights, optimizer, or resume checkpoint is passed.
            ensemble, metadata = train_ensemble(
                records=records, config=model_config, validation_records=validation_records,
                normalization=norm, run_dir=directory, **training_options)
            row['members'] = [
                {**{key: info[key] for key in ('seed', 'best_epoch', 'best_score',
                                              'final_learning_rate') if key in info},
                 'final_epoch': info.get('history', [{}])[-1].get('epoch')}
                for info in metadata]
            _save_state(directory, row, saved_oracle, training_queries, report)
            names = [f'member_{i}/best.pt' for i in range(len(training_config.member_seeds))]
            for name in names:
                if not (directory / name).is_file():
                    raise RuntimeError(f'Missing trained best checkpoint: {name}')
            _save_json(directory / 'ensemble.json', {
                'format': 'mfip-ensemble-v1', 'fidelities': list(FIDELITIES),
                'members': names, 'seeds': list(training_config.member_seeds)})
            del ensemble  # Release training models before loading on inference device.
            ensemble = Ensemble.load(directory, device=inference_device)
            validation = evaluate_ensemble(ensemble, validation_records,
                                           batch_size=inference_config.prediction_batch_size)
            row.update(stage='evaluated', validation=validation)
            _save_state(directory, row, saved_oracle, training_queries, report)
            report['rounds'].append(row)
            _save_report(root, report)
            queries, lookup = [], {}
            if round_index == loop_config.rounds:
                report['status'] = 'completed'
            else:
                eligible = [tuple(q) for q in oracle.eligible_queries()]
                if selection_config.method == 'random' and selection_config.random_fidelity != 'random':
                    eligible = [q for q in eligible if q[1] == selection_config.random_fidelity]
                if any(sid not in ids for sid, _ in eligible):
                    raise ValueError('Eligible query missing from pool geometries')
                if len({sid for sid, _ in eligible}) < selection_config.k:
                    report.update(status='stopped', stop_reason='fewer_than_k_eligible_structures')
                else:
                    queries, lookup, details = _select(ensemble, geometries, records, eligible, oracle,
                                              selection_config, inference_config, round_index, directory)
                    row['selection'] = details
                    if (len(queries) != selection_config.k or
                            len({sid for sid, _ in queries}) != selection_config.k or
                            not set(queries).issubset(set(eligible))):
                        raise RuntimeError('Selection must return K distinct eligible structures')
            selected = [dict(structure_id=sid, fidelity=fidelity,
                             cost=float(oracle.cost_model(next(r for r in geometries
                                                              if r['structure_id'] == sid), fidelity)),
                             score=lookup[(sid, fidelity)].score if lookup else None,
                             utility=lookup[(sid, fidelity)].utility if lookup else None)
                        for sid, fidelity in queries]
            _save_csv(directory / 'selected_queries.csv', selected,
                      ['structure_id', 'fidelity', 'cost', 'score', 'utility'])
            row.update(stage='query_pending', selected_queries=selected)
            _save_state(directory, row, saved_oracle, training_queries, report)
            if queries:
                oracle.query_batch(queries)
            after = oracle.state_dict()
            saved_oracle = after
            row.update(stage='completed', selected_queries=selected,
                       query_cost=after['cumulative_cost'] - state['cumulative_cost'],
                       cost_after_query=after['cumulative_cost'])
            _save_state(directory, row, saved_oracle, training_queries, report)
            _save_report(root, report)
            del ensemble
            if report['status'] != 'running':
                break
    except BaseException as exc:
        report.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                      error=f'{type(exc).__name__}: {exc}')
        if row is not None:
            row['error'] = report['error']
            _save_state(directory, row, saved_oracle, training_queries, report)
        _save_report(root, report)
        raise
    return report
