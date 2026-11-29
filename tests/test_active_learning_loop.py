"""Round accounting, eligibility, and persistence tests without GPU training."""
import json
from pathlib import Path
import tempfile
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from mfip import ModelConfig, TrainingConfig, InferenceConfig
from mfip.data import NormalizationConfig
from mfip.active_learning import AcquisitionScore, ActiveLearningConfig, SelectionConfig, run_active_learning
from mfip.active_learning import loop


def geometry(sid):
    return dict(structure_id=sid, nsites=1, atomic_numbers=[14],
                positions=[[0., 0., 0.]], cell=np.eye(3).tolist(), pbc=[False]*3)


class Cost:
    def __call__(self, row, fidelity):
        return (1 if fidelity == 'pbe' else 4) * (1 + int(row['structure_id'][1:]))

    def to_dict(self):
        return {'test_cost': 'structure_and_fidelity'}


class Oracle:
    cost_model = Cost()

    def __init__(self):
        self.seen = [('s0', 'pbe'), ('s0', 'r2scan')]
        self.batches = []

    def geometries(self):
        return [dict(geometry(f's{i}'), energy='hidden-label-must-not-leak') for i in range(8)]

    def training_records(self):
        return [dict(geometry(sid), fidelity=f, energy=-1., forces=[[.1, .2, .3]])
                for sid, f in self.seen]

    def eligible_queries(self):
        return [(f's{i}', f) for i in range(8) for f in ('pbe', 'r2scan')
                if (f's{i}', f) not in self.seen]

    def state_dict(self):
        return {'budget': None, 'ledger': list(self.seen),
                'cumulative_cost': sum(self.cost_model(geometry(sid), f) for sid, f in self.seen)}

    def query_batch(self, queries):
        assert not set(queries) & set(self.seen)
        self.batches.append(list(queries))
        self.seen.extend(queries)


class Predictor:
    def predict(self, rows, batch_size=8, compute_forces=True):
        assert all('energy' not in r and 'forces' not in r for r in rows)
        n = len(rows)
        v = np.array([int(r['structure_id'][1:]) + 1 for r in rows])
        e = np.arange(3)[:, None, None] * v[None, :, None] * np.array([1., 2.])[None, None, :]
        return {'structure_ids': [r['structure_id'] for r in rows],
                'fidelities': ['pbe', 'r2scan'], 'energy_per_atom_members': e,
                'forces_members': np.repeat(e[..., None], 3, axis=-1),
                'atom_ptr': np.arange(n + 1)}

    def extract_embeddings(self, rows, batch_size=8):
        assert all('energy' not in r and 'forces' not in r for r in rows)
        return {'structure_ids': np.array([r['structure_id'] for r in rows]),
                'embeddings': np.array([[int(r['structure_id'][1:]), 1.] for r in rows])}


class LoopTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.calls = []
        self.norm_counts = []
        self.loaded = []

        def fit(records, config, **kwargs):
            self.norm_counts.append(len(records))
            return {'n': len(records), 'scale_method': kwargs['scale_method']}

        def train(**kwargs):
            self.calls.append(kwargs)
            directory = kwargs['run_dir']
            for i in range(len(kwargs['seeds'])):
                member = directory / f'member_{i}'
                member.mkdir()
                for name in ['best.pt', 'last.pt', 'metrics.csv']:
                    (member / name).write_text('test')
            return object(), [{'seed': seed} for seed in kwargs['seeds']]

        def load(directory, device):
            self.loaded.append((directory, device))
            manifest = json.loads((directory / 'ensemble.json').read_text())
            self.assertTrue(all(name.endswith('/best.pt') for name in manifest['members']))
            return Predictor()

        self.patches = [patch.object(loop, 'fit_normalization', side_effect=fit),
                        patch.object(loop, 'train_ensemble', side_effect=train),
                        patch.object(loop.Ensemble, 'load', side_effect=load),
                        patch.object(loop, 'evaluate_ensemble', return_value={
                            'r2scan_energy_eV_atom': {'mae': .1, 'rmse': .2, 'count': 1}})]
        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(self.tmp.cleanup)
        self.kwargs = dict(model_config=ModelConfig(), normalization_config=NormalizationConfig(),
                           training_config=TrainingConfig(epochs=1, member_seeds=(11, 22, 33), log_every=2),
                           inference_config=InferenceConfig(device='cpu'),
                           selection_config=SelectionConfig(method='random', batch_method='independent', k=2),
                           loop_config=ActiveLearningConfig(rounds=2), run_dir=self.root / 'run')
        self.val = [dict(geometry('v0'), fidelity='r2scan', energy=-1.)]

    def run_loop(self, oracle=None, **changes):
        return run_active_learning(oracle or Oracle(), self.val, **(self.kwargs | changes))

    def test_fresh_training_cost_alignment_and_saved_rounds(self):
        oracle = Oracle()
        report = self.run_loop(oracle)
        self.assertEqual(report['status'], 'completed')
        self.assertEqual(self.norm_counts, [2, 4, 6])
        self.assertEqual(len(self.calls), 3)
        self.assertEqual(len(oracle.batches), 2)
        for i, call in enumerate(self.calls):
            self.assertEqual(call['seeds'], (11, 22, 33))
            self.assertEqual(call['normalization']['n'], 2 + 2*i)
            self.assertNotIn('resume_from', call)
            self.assertEqual(call['log_every'], 2)
            folder = self.root / 'run' / f'round_{i}'
            for name in ['state.json', 'ensemble.json',
                         'selected_queries.csv', 'member_2/metrics.csv', 'member_2/best.pt', 'member_2/last.pt']:
                self.assertTrue((folder / name).is_file(), name)
            row = report['rounds'][i]
            self.assertEqual(row['cost_after_query'], json.loads((folder / 'state.json').read_text())['oracle_state']['cumulative_cost'])
            if i < 2:
                self.assertEqual(row['cost_after_query'], report['rounds'][i+1]['cumulative_cost'])
                self.assertEqual(len({s['structure_id'] for s in row['selected_queries']}), 2)
        self.assertEqual(report['rounds'][-1]['selected_queries'], [])
        self.assertIn('r2scan_energy_eV_atom_mae', (self.root / 'run' / 'metrics.csv').read_text())

    def test_compact_layout_and_report_reload(self):
        report = self.run_loop()
        root = self.root / 'run'
        self.assertEqual(loop.load_active_learning_report(root), report)
        self.assertEqual({p.name for p in root.iterdir()},
                         {'config.json', 'metrics.csv', 'round_0', 'round_1', 'round_2'})
        self.assertEqual({p.name for p in (root / 'round_0').iterdir()},
                         {'member_0', 'member_1', 'member_2', 'ensemble.json',
                          'state.json', 'selected_queries.csv', 'predictions'})

    def test_query_failure_preserves_pending_selection_and_old_state(self):
        oracle = Oracle()
        before = oracle.state_dict()
        with patch.object(oracle, 'query_batch', side_effect=RuntimeError('query failed')):
            with self.assertRaisesRegex(RuntimeError, 'query failed'):
                self.run_loop(oracle)
        root = self.root / 'run'
        row = json.loads((root / 'round_0/state.json').read_text())
        self.assertEqual(row['stage'], 'query_pending')
        self.assertEqual(len(loop.load_active_learning_report(root)['rounds'][0]['selected_queries']), 2)
        saved = json.loads((root / 'round_0/state.json').read_text())['oracle_state']
        self.assertEqual(saved, json.loads(json.dumps(before)))
        self.assertEqual(loop.load_active_learning_report(root)['status'], 'failed')

    def test_all_scored_paths(self):
        for method in ['predictive_variance', 'cross_fidelity_variance_reduction']:
            for batch in ['independent', 'weighted_lcmd']:
                with self.subTest(method=method, batch=batch):
                    root = self.root / (method + batch)
                    selection = SelectionConfig(method=method, batch_method=batch, k=2)
                    report = self.run_loop(selection_config=selection, run_dir=root,
                                           loop_config=ActiveLearningConfig(rounds=1))
                    row = report['rounds'][0]
                    self.assertEqual(len({q['structure_id'] for q in row['selected_queries']}), 2)
                    self.assertTrue((root / 'round_0/predictions/pool_variances.npz').exists())
                    self.assertEqual(loop.load_active_learning_report(root), report)
                    self.assertTrue((root / 'round_0/predictions/acquisition_scores.csv').exists())
                    for q in row['selected_queries']:
                        self.assertAlmostEqual(q['score'], q['utility'] / q['cost'])
                    if batch == 'weighted_lcmd':
                        self.assertIn('trace', json.loads((root / 'round_0/state.json').read_text())['selection'])

    def test_center_mode_controls_historical_upgrade_and_is_saved(self):
        scores = [AcquisitionScore('s1', 'r2scan', 100),
                  AcquisitionScore('s2', 'pbe', 1)]
        for mode, expected in [('batch_only', ['s1', 's2']),
                               ('training_and_batch', ['s2', 's1'])]:
            with self.subTest(mode=mode):
                oracle = Oracle()
                oracle.seen = [('s1', 'pbe')]
                selection = SelectionConfig(method='predictive_variance', k=2)
                if mode == 'training_and_batch':
                    selection = replace(selection, lcmd_center_mode=mode)
                root = self.root / mode
                with patch.object(loop, 'score_predictive_variance', return_value=scores):
                    report = self.run_loop(oracle, selection_config=selection, run_dir=root,
                                           loop_config=ActiveLearningConfig(rounds=1))
                queries = report['rounds'][0]['selected_queries']
                self.assertEqual([q['structure_id'] for q in queries], expected)
                self.assertIn(('s1', 'r2scan'), oracle.batches[0])
                saved = json.loads((root / 'round_0/state.json').read_text())['selection']
                self.assertEqual(saved['lcmd_center_mode'], mode)
                if mode == 'batch_only':
                    self.assertEqual(saved['trace'][0]['fallback'], 'no_centers')
                self.assertEqual(loop.load_active_learning_report(root), report)

    def test_no_partial_batch_and_random_fidelity_filter(self):
        oracle = Oracle()
        oracle.seen += [(f's{i}', 'pbe') for i in range(1, 7)]
        report = self.run_loop(oracle, selection_config=replace(self.kwargs['selection_config'], random_fidelity='pbe'))
        self.assertEqual(report['stop_reason'], 'fewer_than_k_eligible_structures')
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(oracle.batches, [])

    def test_random_reproducible_and_upgrades_allowed(self):
        first = Oracle()
        # Only HF upgrades remain for the candidate structures.
        first.seen += [(f's{i}', 'pbe') for i in range(1, 8)]
        second = Oracle()
        second.seen = list(first.seen)
        self.run_loop(first)
        self.run_loop(second, run_dir=self.root / 'again')
        self.assertEqual(first.batches, second.batches)
        self.assertTrue(all(f == 'r2scan' for batch in first.batches for _, f in batch))
        self.assertFalse((self.root / 'run/round_0/predictions/pool_variances.npz').exists())

    def test_reject_overlap_budget_and_existing_output(self):
        with self.assertRaises(ValueError):
            run_active_learning(Oracle(), [dict(geometry('s1'), fidelity='pbe')], **self.kwargs)
        oracle = Oracle()
        with patch.object(oracle, 'state_dict', return_value={'budget': 10}):
            with self.assertRaises(ValueError):
                self.run_loop(oracle)
        self.assertFalse(self.calls)
        self.kwargs['run_dir'].mkdir()
        with self.assertRaises(FileExistsError):
            self.run_loop()

    def test_failure_preserves_prior_round(self):
        original = loop.train_ensemble.side_effect
        def train(**kw):
            if kw['run_dir'].name == 'round_1':
                raise RuntimeError('test failure')
            return original(**kw)
        with patch.object(loop, 'train_ensemble', side_effect=train):
            with self.assertRaisesRegex(RuntimeError, 'test failure'):
                self.run_loop()
        report = loop.load_active_learning_report(self.root / 'run')
        self.assertEqual(report['status'], 'failed')
        self.assertTrue((self.root / 'run/round_0/state.json').exists())
        self.assertTrue((self.root / 'run/round_1/state.json').exists())

    def test_round_config(self):
        for n in [-1, True, 1.5]:
            with self.assertRaises(ValueError):
                ActiveLearningConfig(rounds=n)
        report = self.run_loop(loop_config=ActiveLearningConfig(rounds=0))
        self.assertEqual(len(report['rounds']), 1)


if __name__ == '__main__':
    unittest.main()
