"""Config validation and compatibility with existing normalization functions."""
import unittest
from dataclasses import replace
import numpy as np
from mfip import ModelConfig
from mfip.data import NormalizationConfig, fit_normalization
from mfip.active_learning import SelectionConfig


class ExperimentConfigTest(unittest.TestCase):
    def test_normalization_matches_direct_arguments(self):
        model = ModelConfig(species=(14,))
        rows = [dict(structure_id='si', fidelity=f, nsites=1,
                     atomic_numbers=[14], positions=[[0., 0., 0.]],
                     cell=np.eye(3)*10, pbc=[False]*3,
                     energy=-5., forces=[[1., 2., 3.]])
                for f in ['pbe', 'r2scan']]
        for method in ['isolated_atom', 'composition_fit', 'per_atom_mean', 'provided']:
            for scale in ['forces_rms', 'per_type_forces_rms']:
                shifts = {'pbe': {'Si': -3.}, 'r2scan': {'Si': -4.}} if method == 'provided' else None
                config = NormalizationConfig(shift_method=method, scale_method=scale, shifts=shifts)
                got = fit_normalization(rows, model, **config.to_kwargs())
                expected = fit_normalization(rows, model, shift_method=method, scale_method=scale, shifts=shifts)
                self.assertEqual(got, expected)

    def test_invalid_normalization_choices(self):
        for kw in [dict(shift_method='typo'), dict(scale_method='typo'),
                   dict(fit_weighting='typo'), dict(reference_source='typo'),
                   dict(shift_method='provided'), dict(shifts={})]:
            with self.assertRaises(ValueError): NormalizationConfig(**kw)

    def test_selection_paths_and_invalid_combinations(self):
        default = SelectionConfig()
        self.assertTrue(default.weight_clusters and default.weight_points)
        self.assertEqual(default.lcmd_center_mode, 'batch_only')
        self.assertEqual(replace(default, lcmd_center_mode='training_and_batch').lcmd_center_mode,
                         'training_and_batch')
        for mode in ['random', 'pbe', 'r2scan']:
            config = replace(default, method='random', batch_method='independent', random_fidelity=mode)
            self.assertEqual(config.random_fidelity, mode)
        for kw in [dict(method='random'), dict(method='bad'), dict(batch_method='bad'),
                   dict(target_quantity='bad'), dict(hf_fidelity='bad'), dict(k=-1),
                   dict(k=True), dict(seed=-1), dict(seed=True), dict(weight_points=1),
                   dict(weight_clusters=1), dict(random_fidelity='bad'), dict(lcmd_center_mode='bad')]:
            with self.assertRaises(ValueError): replace(default, **kw)


if __name__ == '__main__': unittest.main()
