"""Independent energy/force acquisition, units, eligibility and cost checks."""
import unittest

import numpy as np

from mfip.active_learning import (CostModel,
                                  predict_variances, score_predictive_variance, select_top_k)


def geometry(sid, n):
    return dict(structure_id=sid, nsites=n, atomic_numbers=[3]*n,
                positions=np.zeros((n,3)).tolist(),cell=(np.eye(3)*10).tolist(),pbc=[True]*3)


class FakeEnsemble:
    def __init__(self, multiplier=1): self.calls=0;self.multiplier=multiplier
    def predict(self, rows, **kwargs):
        self.calls+=1
        assert kwargs['compute_forces']
        assert all('energy' not in r and 'forces' not in r for r in rows)
        n=sum(r['nsites'] for r in rows)
        # Reversed fidelity order deliberately tests lookup by name.
        e=np.zeros((2,len(rows),2));e[1,:,0]=4;e[1,:,1]=2
        f=np.zeros((2,n,2,3));f[1,:,0,:]=6;f[1,:,1,:]=2
        return dict(structure_ids=[r['structure_id'] for r in rows],
                    fidelities=['r2scan','pbe'],
                    energy_per_atom_members=e*self.multiplier,
                    forces_members=f*self.multiplier,
                    atom_ptr=np.r_[0,np.cumsum([r['nsites'] for r in rows])])


class VarianceTest(unittest.TestCase):
    def setUp(self):
        self.rows = [geometry("a", 1), geometry("b", 2)]
        self.queries = [("a", "pbe"), ("b", "r2scan")]
        self.cost = CostModel(method="fidelity_only")

    def test_batched_variances_and_each_quantity(self):
        fake = FakeEnsemble()
        labeled = [dict(r, energy=999, forces="hidden") for r in self.rows]
        pred = predict_variances(fake, labeled, batch_size=1)
        self.assertEqual(fake.calls, 2)
        np.testing.assert_allclose(pred["energy_variance"], [[8, 2], [8, 2]])
        np.testing.assert_allclose(pred["force_variance"], [[18, 2], [18, 2]])
        for quantity, utilities, scores in [("energy", [2, 8], [2, 2]),
                                             ("forces", [2, 18], [2, 4.5])]:
            got = score_predictive_variance(pred, self.rows, self.queries,
                target_quantity=quantity, cost_model=self.cost)
            np.testing.assert_allclose([s.utility for s in got], utilities)
            np.testing.assert_allclose([s.score for s in got], scores)
            self.assertEqual([s.query for s in got], self.queries)
            other = "force_variance" if quantity == "energy" else "energy_variance"
            changed = dict(pred); changed.pop(other)
            self.assertEqual(got, score_predictive_variance(changed, self.rows, self.queries,
                target_quantity=quantity, cost_model=self.cost))

    def test_unit_conversion_scales_scores_not_rankings(self):
        for quantity in ("energy", "forces"):
            runs = [score_predictive_variance(predict_variances(FakeEnsemble(f), self.rows),
                self.rows, self.queries, target_quantity=quantity, cost_model=self.cost)
                for f in (1, 1000)]
            np.testing.assert_allclose(np.array([s.score for s in runs[0]])*1e6,
                                       [s.score for s in runs[1]])
            self.assertEqual([s.query for s in select_top_k(runs[0], 2)],
                             [s.query for s in select_top_k(runs[1], 2)])

    def test_validation_empty_and_budget(self):
        pred = predict_variances(FakeEnsemble(), self.rows)
        kw = dict(target_quantity="forces", cost_model=self.cost)
        self.assertEqual(score_predictive_variance(pred, self.rows, [], **kw), [])
        for rows, queries in [(self.rows[::-1], self.queries),
                              (self.rows, [("a", "pbe")]*2),
                              (self.rows, [("missing", "pbe")])]:
            with self.assertRaises(ValueError):
                score_predictive_variance(pred, rows, queries, **kw)
        with self.assertRaises(ValueError):
            score_predictive_variance(pred, self.rows, [], target_quantity="both", cost_model=self.cost)
        for value in (float("nan"), -1.):
            bad = dict(pred); bad["force_variance"] = pred["force_variance"].copy()
            bad["force_variance"][0, 0] = value
            with self.assertRaises(ValueError): score_predictive_variance(bad, self.rows, [], **kw)
        scores = score_predictive_variance(pred, self.rows, self.queries, **kw)
        self.assertEqual([s.query for s in select_top_k(scores, 2, budget=1)], [("a", "pbe")])
        fake = FakeEnsemble(); empty = predict_variances(fake, [])
        self.assertEqual(fake.calls, 0)
        self.assertEqual(score_predictive_variance(empty, [], [], **kw), [])


if __name__ == "__main__": unittest.main()
