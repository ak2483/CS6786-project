"""Small regression checks for scientific matching and completeness safeguards."""
import copy
import unittest

from audit_data import geometry_equal, invalid_reasons, selected


class AuditSafeguards(unittest.TestCase):
    def setUp(self):
        self.row = {"atomic_numbers": [12, 8], "pbc": [True, True, True], "nsites": 2,
                    "cell": [[3., 0., 0.], [0., 3., 0.], [0., 0., 3.]],
                    "positions": [[0., 0., 0.], [1., 1., 1.]],
                    "energy": -10., "atomic_forces": [[0., 0., 0.], [1., 0., 0.]],
                    "method": "DFT-PBE", "has_forces": True, "parent_id": "mp-1"}

    def test_exact_binary_chemical_selection(self):
        self.assertTrue(selected(["O", "Si"]))
        for species in [["O"], ["Si"], ["O", "Fe"], ["O", "Si", "Li"], ["Si", "Li"]]:
            self.assertFalse(selected(species))

    def test_atom_permutation_is_not_a_valid_ordered_pair(self):
        other = copy.deepcopy(self.row)
        other["atomic_numbers"].reverse()
        other["positions"].reverse()
        self.assertFalse(geometry_equal(self.row, other))

    def test_displaced_geometry_is_rejected(self):
        other = copy.deepcopy(self.row)
        other["positions"][0][0] += 1e-5
        self.assertFalse(geometry_equal(self.row, other))
        self.assertTrue(geometry_equal(self.row, copy.deepcopy(self.row)))

    def test_nonfinite_and_incomplete_forces_are_rejected(self):
        self.assertEqual(invalid_reasons(self.row, "pbe"), [])
        for forces in [[[float("nan"), 0., 0.], [0., 0., 0.]], [[0., 0., 0.]], None]:
            other = dict(self.row, atomic_forces=forces)
            self.assertIn("invalid_atomic_forces", invalid_reasons(other, "pbe"))

    def test_wrong_fidelity_and_missing_parent_are_rejected(self):
        self.assertIn("wrong_method", invalid_reasons(self.row, "r2scan"))
        self.assertIn("missing_parent", invalid_reasons(dict(self.row, parent_id=None), "pbe"))


if __name__ == "__main__":
    unittest.main()
