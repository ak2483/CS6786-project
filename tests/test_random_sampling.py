"""Random baseline contracts and sampling-bias regression checks."""
import unittest
from collections import Counter

import numpy as np
from mfip.active_learning import select_random


class RandomSamplingTest(unittest.TestCase):
    def setUp(self):
        self.eligible = [("a", "pbe"), ("a", "r2scan"),
                         ("b", "pbe"), ("c", "r2scan")]

    def test_eligibility_unique_structures_and_exhaustion(self):
        for mode in ("random", "pbe", "r2scan"):
            expected = {sid for sid, f in self.eligible if mode == "random" or f == mode}
            selected = select_random(self.eligible, 50, fidelity=mode, seed=12)
            self.assertEqual({sid for sid, _ in selected}, expected)
            self.assertEqual(len(selected), len(expected))
            self.assertTrue(set(selected) <= set(self.eligible))
            if mode != "random":
                self.assertTrue(all(f == mode for _, f in selected))
        self.assertEqual(select_random([], 50, seed=0), [])
        self.assertEqual(select_random(self.eligible, 0, seed=0), [])
        self.assertEqual(select_random([("a", "pbe")], 1, fidelity="r2scan"), [])

    def test_seed_order_duplicates_and_global_rng(self):
        expected = select_random(self.eligible, 2, seed=314)
        self.assertEqual(expected, select_random(reversed(self.eligible), 2, seed=314))
        self.assertEqual(expected, select_random(self.eligible * 5, 2, seed=314))
        np.random.seed(77)
        control = np.random.random(5)
        np.random.seed(77)
        select_random(self.eligible, 2, seed=314)
        np.testing.assert_array_equal(control, np.random.random(5))
        outcomes = {tuple(select_random(self.eligible, 2, seed=s)) for s in range(20)}
        self.assertGreater(len(outcomes), 1)

    def test_uniform_structures_not_uniform_pairs(self):
        # Uniform pair sampling would wrongly choose a with probability 2/3.
        pool = [("a", "pbe"), ("a", "r2scan"), ("b", "pbe")]
        draws = [select_random(pool, 1, seed=s)[0] for s in range(4000)]
        counts = Counter(s for s, f in draws)
        self.assertAlmostEqual(counts["a"] / len(draws), 0.5, delta=0.035)
        levels = Counter(f for s, f in draws if s == "a")
        self.assertAlmostEqual(levels["pbe"] / counts["a"], 0.5, delta=0.045)

    def test_validation(self):
        for k in (-1, True, 2.5):
            with self.assertRaises(ValueError): select_random(self.eligible, k)
        for mode in (None, "hf", "weighted_lcmd"):
            with self.assertRaises(ValueError): select_random(self.eligible, 1, fidelity=mode)
        for seed in (-1, True, 1.5):
            with self.assertRaises(ValueError): select_random(self.eligible, 1, seed=seed)
        for pool in ([('', 'pbe')], [('a', 'bad')], [('a',)], ['ab']):
            with self.assertRaises(ValueError): select_random(pool, 1)


if __name__ == '__main__':
    unittest.main()
