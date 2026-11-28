"""Analytical and interface checks for marginal HF variance reduction."""
import unittest

import numpy as np

from mfip.active_learning import (CostModel, predict_variances,
                                  score_predictive_variance, score_cross_fidelity_variance_reduction, select_top_k)


def geometry(sid, n=1):
    return dict(structure_id=sid, nsites=n, atomic_numbers=[3]*n,
                positions=np.zeros((n, 3)).tolist(), cell=(np.eye(3)*10).tolist(), pbc=[True]*3)


class Predictor:
    def __init__(self, reverse=False, units=1., lf_factor=1., constant=False):
        self.reverse, self.units, self.lf_factor, self.constant = reverse, units, lf_factor, constant
        self.calls = 0

    def predict(self, rows, **kwargs):
        self.calls += 1
        assert kwargs['compute_forces']
        assert all('energy' not in row and 'forces' not in row for row in rows)
        x = np.array([-1., 1., -1., 1.])
        z = np.array([-1., -1., 1., 1.])
        if self.constant:
            x, z = np.array([-1., 0., 1.]), np.array([1., -2., 1.])
        e = np.tile(np.stack([x, x+z], axis=-1)[:, None], (1, len(rows), 1))
        force = np.stack([np.stack([x, np.zeros_like(x), x], axis=-1),
                          np.stack([x+z, z, -2*x], axis=-1)], axis=1)
        factors = np.concatenate([np.arange(1, r['nsites']+1) for r in rows])
        f = force[:, None] * factors[None, :, None, None]
        e[:, :, 0] = e[:, :, 0]*self.lf_factor + 20.
        f[:, :, 0] = f[:, :, 0]*self.lf_factor + 20.
        if self.constant:
            e[:, :, 0] = 0.1
            f[:, :, 0] = 0.1
            f[:, :, 1, 2] = 0.1
        levels = ['pbe', 'r2scan']
        if self.reverse:
            e, f, levels = e[:, :, ::-1], f[:, :, ::-1], levels[::-1]
        return dict(structure_ids=[r['structure_id'] for r in rows], fidelities=levels,
                    energy_per_atom_members=e*self.units, forces_members=f*self.units,
                    atom_ptr=np.r_[0, np.cumsum([r['nsites'] for r in rows])])


class ReductionTest(unittest.TestCase):
    def setUp(self):
        self.rows = [geometry('a'), geometry('b', 2)]
        self.queries = [('a', 'pbe'), ('a', 'r2scan'), ('b', 'pbe'), ('b', 'r2scan')]
        self.cost = CostModel(method='fidelity_only')

    def score(self, p, **kwargs):
        return score_cross_fidelity_variance_reduction(p, self.rows, self.queries,
                                         target_quantity="forces", cost_model=self.cost, **kwargs)

    def test_analytical_covariance_and_componentwise_averaging(self):
        fake = Predictor()
        labeled = [dict(r, energy=9999., forces='must not reach predictor') for r in self.rows]
        p = predict_variances(fake, labeled, batch_size=1)
        self.assertEqual(fake.calls, 2)
        # x,z are orthogonal: var(x)=4/3, var(x+z)=8/3.
        np.testing.assert_allclose(p['energy_variance_reduction'][:, 0, 1], 4/3)
        np.testing.assert_allclose(p['energy_variance_reduction'][:, 1, 1], 8/3)
        # Force reductions [4/3, 0, 16/3]; average AFTER reducing components.
        np.testing.assert_allclose(p['force_variance_reduction'][:, 0, 1], [20/9, 50/9])
        np.testing.assert_allclose(p['force_variance_reduction'][:, 1, 1], [28/9, 70/9])
        got = self.score(p)
        self.assertAlmostEqual(got[0].utility, 20/9)
        energy = score_cross_fidelity_variance_reduction(p, self.rows, self.queries,
            target_quantity="energy", cost_model=self.cost)
        np.testing.assert_allclose([s.utility for s in energy], [4/3, 8/3, 4/3, 8/3])
        np.testing.assert_allclose([s.score for s in energy], [4/3, 2/3, 4/3, 2/3])
        energy_only = {k:v for k,v in p.items() if not k.startswith("force")}
        self.assertEqual(energy, score_cross_fidelity_variance_reduction(
            energy_only, self.rows, self.queries, target_quantity="energy", cost_model=self.cost))
        self.assertEqual(got[0].cost, 1.)
        self.assertEqual(got[1].cost, 4.)
        self.assertAlmostEqual(got[1].score, got[1].utility/4)
        baseline = score_predictive_variance(p, self.rows, self.queries, target_quantity="forces", cost_model=self.cost)
        for i in (1, 3):
            self.assertEqual(got[i], baseline[i])

    def test_fidelity_order_batching_and_cache_roundtrip(self):
        import tempfile
        from pathlib import Path
        a = predict_variances(Predictor(), self.rows, batch_size=1)
        b = predict_variances(Predictor(reverse=True), self.rows, batch_size=2)
        np.testing.assert_allclose([s.score for s in self.score(a)], [s.score for s in self.score(b)])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'summary.npz'
            np.savez_compressed(path, **a)
            with np.load(path, allow_pickle=False) as saved:
                restored = dict(saved)
            self.assertEqual(self.score(a), self.score(restored))

    def test_units_and_lf_affine_transformation(self):
        expected = self.score(predict_variances(Predictor(), self.rows))
        for factor in (3., -2.):
            transformed = self.score(predict_variances(Predictor(lf_factor=factor), self.rows))
            np.testing.assert_allclose([s.score for s in expected], [s.score for s in transformed])
        p = predict_variances(Predictor(units=1000), self.rows)
        converted = score_cross_fidelity_variance_reduction(p, self.rows, self.queries,
                                             target_quantity="forces", cost_model=self.cost)
        np.testing.assert_allclose(np.array([s.score for s in expected])*1e6, [s.score for s in converted])

    def test_three_members_constant_query_and_target(self):
        p = predict_variances(Predictor(constant=True), self.rows)
        np.testing.assert_array_equal(p['energy_variance'][:, 0], 0.)
        np.testing.assert_array_equal(p['force_variance'][:, 0], 0.)
        np.testing.assert_array_equal(p['energy_variance_reduction'][:, 0, 1], 0.)
        np.testing.assert_array_equal(p['force_variance_reduction'][:, 0, 1], 0.)
        got = self.score(p)
        self.assertEqual(got[0].utility, 0.)
        self.assertGreater(got[1].utility, 0.)

    def test_zero_perfect_and_uncorrelated_components(self):
        from mfip.active_learning.variance import _component_moments
        x = np.array([-1., 0., 1.])
        z = np.array([1., -2., 1.])
        for y, expected in [(2*x, 4.), (-2*x, 4.), (z, 0.), (np.full(3, .1), 0.)]:
            v, r = _component_moments(np.stack([x, y], axis=-1))
            self.assertAlmostEqual(r[0, 1], expected)
            self.assertEqual(r[1, 1], v[1])
        v, r = _component_moments(np.full((3, 2), .1))
        np.testing.assert_array_equal(v, 0.)
        np.testing.assert_array_equal(r, 0.)

    def test_eligibility_budget_and_empty(self):
        p = predict_variances(Predictor(), self.rows)
        selected = select_top_k(self.score(p), 10, budget=2.)
        self.assertEqual({s.query for s in selected}, {('a', 'pbe'), ('b', 'pbe')})
        subset = score_cross_fidelity_variance_reduction(p, self.rows, [('a', 'r2scan')],
                                          target_quantity="forces", cost_model=self.cost)
        self.assertEqual([s.query for s in subset], [('a', 'r2scan')])
        for queries in ([('missing', 'pbe')], [('a', 'pbe')]*2):
            with self.assertRaises(ValueError):
                score_cross_fidelity_variance_reduction(p, self.rows, queries, target_quantity="forces", cost_model=self.cost)
        with self.assertRaises(ValueError):self.score(p, hf_fidelity="invalid")
        fake = Predictor()
        empty = predict_variances(fake, [])
        self.assertEqual(fake.calls, 0)
        self.assertEqual(score_cross_fidelity_variance_reduction(empty, [], [], target_quantity="forces", cost_model=self.cost), [])

    def test_old_or_invalid_cache_rejected(self):
        p = predict_variances(Predictor(), self.rows)
        old = {k:v for k,v in p.items() if not k.endswith('_reduction')}
        with self.assertRaisesRegex(ValueError, 'rerun predict_variances'):self.score(old)
        for bad in (np.nan, -1., 100.):
            changed = dict(p)
            changed['force_variance_reduction'] = p['force_variance_reduction'].copy()
            changed['force_variance_reduction'][0, 0, 1] = bad
            with self.assertRaises(ValueError):self.score(changed)
        changed = dict(p)
        changed['force_variance_reduction'] = p['force_variance_reduction'][:, 0]
        with self.assertRaises(ValueError):self.score(changed)


if __name__ == '__main__':
    unittest.main()
