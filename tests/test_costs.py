"""Cost geometry, joint query ranking and budget regression checks."""
import unittest
from dataclasses import FrozenInstanceError

import numpy as np

from mfip.active_learning import CostModel, AcquisitionScore, apply_costs, score_uncertainty, select_top_k


def geometry(sid="a", length=10.):
    return {"structure_id": sid, "nsites": 2, "atomic_numbers": [3, 8],
            "cell": (np.eye(3) * length).tolist(), "positions": [[0, 0, 0], [1, 1, 1]],
            "pbc": [True, True, True]}


class CostsTest(unittest.TestCase):
    def test_cubic_cell_and_fidelity_ratio(self):
        model = CostModel()
        d = model.descriptors(geometry())
        self.assertEqual(d['n_electrons'], 9)
        self.assertEqual(d['kmesh'], (3, 3, 3))
        self.assertAlmostEqual(d['volume_A3'], 1000.)
        expected = 27 * 9 ** .636 * 1000 ** 1.342
        self.assertAlmostEqual(model(geometry(), 'pbe') / expected, 1.)
        self.assertEqual(model(geometry(), 'r2scan') / model(geometry(), 'pbe'), 4.)

    def test_skew_cell_and_rotation(self):
        from ase.cell import Cell
        g = geometry()
        g['cell'] = [[3, 0, 0], [1, 4, 0], [-2, .5, 5]]
        model = CostModel()
        reciprocal = 2 * np.pi * Cell(g['cell']).reciprocal().array
        expected = tuple(np.ceil(np.linalg.norm(reciprocal, axis=1) / .22).astype(int))
        self.assertEqual(model.descriptors(g)['kmesh'], expected)
        value = model(g, 'pbe')
        rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        g['cell'] = (np.asarray(g['cell']) @ rotation).tolist()
        self.assertAlmostEqual(model(g, 'pbe') / value, 1.)

    def test_uniform_cost_ignores_geometry_and_fidelity_multipliers(self):
        model = CostModel(method='uniform', pbe_cost=7., r2scan_cost=99.)
        for row in ({}, geometry(length=2.), geometry(length=100.)):
            for fidelity in ('pbe', 'r2scan'):
                self.assertEqual(model(row, fidelity), 1.)
        with self.assertRaises(ValueError): model({}, 'unknown')
        rows = [geometry('a'), geometry('b')]
        raw = [AcquisitionScore('a', 'pbe', 3.), AcquisitionScore('a', 'r2scan', 8.),
               AcquisitionScore('b', 'pbe', 1.)]
        scores = apply_costs(raw, rows, model)
        self.assertEqual([s.score for s in scores], [3., 8., 1.])
        self.assertEqual([s.cost for s in scores], [1., 1., 1.])
        self.assertEqual([s.query for s in select_top_k(scores, 3, budget=2)],
                         [('a', 'r2scan'), ('a', 'pbe')])
        settings = model.to_dict()
        self.assertEqual(settings['method'], 'uniform')
        settings.pop('definition'); settings.pop('units')
        self.assertEqual(CostModel(**settings)({}, 'r2scan'), 1.)
        self.assertEqual(CostModel().method, 'structure_aware')

    def test_fixed_mode_and_validation(self):
        m = CostModel(method='fidelity_only')
        self.assertEqual(m({}, 'pbe'), 1.)
        self.assertEqual(m({}, 'r2scan'), 4.)
        with self.assertRaises(FrozenInstanceError): m.method = 'structure_aware'
        for kwargs in [{'method':'bad'}, {'r2scan_cost':0}, {'kspacing':float('nan')}]:
            with self.assertRaises(ValueError): CostModel(**kwargs)
        for change in [{'atomic_numbers':[1, 8]}, {'charge':1}, {'pbc':[False]*3}, {'cell':np.zeros((3,3))}]:
            with self.assertRaises(ValueError): CostModel()({**geometry(), **change}, 'pbe')

    def test_joint_ranking_and_budget(self):
        rows = [geometry('a'), geometry('b')]
        raw = [AcquisitionScore('a','pbe',3.), AcquisitionScore('a','r2scan',8.),
               AcquisitionScore('b','pbe',1.)]
        scores = apply_costs(raw, rows, CostModel(method='fidelity_only'))
        self.assertEqual([s.score for s in scores], [3.,2.,1.])
        self.assertEqual([s.utility for s in scores], [3.,8.,1.])
        self.assertEqual([s.query for s in select_top_k(scores, 3, budget=2)], [('a','pbe'),('b','pbe')])
        self.assertEqual(select_top_k(scores,0,budget=10), [])
        with self.assertRaises(ValueError): apply_costs(scores, rows, CostModel())
        with self.assertRaises(ValueError): select_top_k(raw,1,budget=10)

    def test_predictor_scores_both_eligible_fidelities(self):
        class Predictor:
            def predict(self, rows, **kwargs):
                assert all('energy' not in r for r in rows)
                return {'structure_ids':[r['structure_id'] for r in rows],
                        'fidelities':['pbe','r2scan'],
                        'energy_per_atom_members':np.tile(
                            np.array([[[0.,0.]], [[2.,4.]]]), (1,len(rows),1))}
        g = {**geometry(), 'energy':-100}
        scores = score_uncertainty(Predictor(), [g], [('a','pbe'),('a','r2scan')],
                                  fidelity=None, cost_model=CostModel(method='fidelity_only'))
        self.assertEqual([s.utility for s in scores], [2.,8.])
        self.assertEqual([s.score for s in scores], [2.,2.])
        scores = score_uncertainty(Predictor(), [g], [('a','r2scan')], fidelity=None)
        self.assertEqual([s.query for s in scores], [('a','r2scan')])


if __name__ == '__main__':
    unittest.main()
