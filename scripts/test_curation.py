import unittest

from pymatgen.core import Lattice, Structure

from review_curation import closest_contact, make_matcher, matching_cells, parent_groups, supercell_matrices, volume_difference


class CurationChecks(unittest.TestCase):
    def setUp(self):
        self.s = Structure(Lattice.cubic(4), ["Mg", "O"], [[0, 0, 0], [.5, .5, .5]])
        self.matcher = make_matcher({"ltol": .01, "stol": .03, "angle_tol": 1.0})

    def test_translation_and_atom_permutation_match(self):
        t = Structure(self.s.lattice, ["O", "Mg"], [[.7, .8, .9], [.2, .3, .4]])
        self.assertTrue(self.matcher.fit(self.s, t, symmetric=True))

    def test_integer_supercell_matches(self):
        t = self.s.copy()
        t.make_supercell([2, 1, 1])
        self.assertTrue(self.matcher.fit(self.s, t, symmetric=True))
        self.assertAlmostEqual(volume_difference(self.s, t), 0)

    def test_noninteger_cell_multiplicities_and_different_repeat_directions(self):
        base = Structure(Lattice.orthorhombic(3, 4, 5), ["Mg", "O"],
                         [[0, 0, 0], [.3, .4, .5]])
        s, t = base.copy(), base.copy()
        s.make_supercell([2, 1, 1])
        t.make_supercell([1, 3, 1])
        result = matching_cells(s, t, self.matcher, {"ltol": .01, "angle_tol": 1.0})
        self.assertIsNotNone(result)
        self.assertEqual([len(c) for c in result], [12, 12])
        self.assertEqual(len(list(supercell_matrices(2))), 7)
        self.assertEqual(len(list(supercell_matrices(3))), 13)

    def test_large_displacement_and_wrong_species_do_not_match(self):
        t = self.s.copy()
        t.translate_sites([1], [.15, 0, 0])
        self.assertFalse(self.matcher.fit(self.s, t, symmetric=True))
        t.replace(0, "Ca")
        self.assertFalse(self.matcher.fit(self.s, t, symmetric=True))

    def test_volume_scaling_is_not_removed(self):
        t = self.s.copy()
        t.scale_lattice(t.volume * 1.1)
        self.assertFalse(self.matcher.fit(self.s, t, symmetric=True))
        self.assertAlmostEqual(volume_difference(self.s, t), .1)

    def test_periodic_contact_across_boundary(self):
        s = Structure(Lattice.cubic(4), ["Mg", "O"], [[.01, 0, 0], [.99, 0, 0]])
        self.assertAlmostEqual(closest_contact(s)["distance_A"], .08)

    def test_periodic_contact_includes_self_images(self):
        s = Structure(Lattice.cubic(2), ["Mg"], [[0, 0, 0]])
        self.assertAlmostEqual(closest_contact(s)["distance_A"], 2)

    def test_group_union_includes_all_parent_siblings_and_transitive_links(self):
        rows = [{"parent_id": p} for p in ["a", "a", "b", "c", "d"]]
        mapping, merged = parent_groups(rows, [{"parent_ids": ["a", "b"]}, {"parent_ids": ["b", "c"]}])
        self.assertEqual(mapping["a"], mapping["c"])
        self.assertNotEqual(mapping["a"], mapping["d"])
        self.assertEqual(merged[0]["structures"], 4)


if __name__ == "__main__":
    unittest.main()
