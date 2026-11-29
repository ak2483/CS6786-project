"""LCMD checks against hand calculations and a recomputing reference."""
import unittest
import numpy as np
from mfip.active_learning import AcquisitionScore, select_lcmd, select_top_k


def table(ids, values):
    return {"structure_ids": ids, "embeddings": np.asarray(values, dtype=float)}


class LCMDTest(unittest.TestCase):
    def setUp(self):
        self.pool = table(["a", "b", "c"], [[2], [4], [13]])
        self.train = table(["t0", "t1"], [[0], [10]])

    def run_selection(self, scores, k=1, **kw):
        return select_lcmd(scores, k, pool_embeddings=self.pool,
                           training_embeddings=self.train, **kw)

    def test_cluster_and_point_weights_independently(self):
        scores = [AcquisitionScore("a", "pbe", 1), AcquisitionScore("b", "pbe", 1),
                  AcquisitionScore("c", "pbe", 10)]
        self.assertEqual(self.run_selection(scores)[0].structure_id, "c")
        self.assertEqual(self.run_selection(scores, weight_clusters=False)[0].structure_id, "b")
        scores[0] = AcquisitionScore("a", "pbe", 10)
        scores[2] = AcquisitionScore("c", "pbe", 1)
        self.assertEqual(self.run_selection(scores)[0].structure_id, "a")
        self.assertEqual(self.run_selection(scores, weight_points=False)[0].structure_id, "b")

    def test_fidelity_collapse_no_double_cost_and_unique_topk(self):
        scores = [AcquisitionScore("a", "pbe", 3, utility=3, cost=1),
                  AcquisitionScore("a", "r2scan", 4, utility=16, cost=4),
                  AcquisitionScore("b", "pbe", 0.01)]
        selected, trace = self.run_selection(iter(scores), 5, return_trace=True)
        self.assertEqual([s.query for s in selected], [("a", "r2scan"), ("b", "pbe")])
        self.assertIs(selected[0], scores[1])
        self.assertAlmostEqual(trace[0]["selection_priority"], 4*4)
        self.assertEqual([s.query for s in select_top_k(scores, 2, unique_structures=True)],
                         [("a", "r2scan"), ("b", "pbe")])
        self.assertEqual([s.structure_id for s in select_top_k(scores, 2)], ["a", "a"])

    def test_new_center_reduces_remaining_distance(self):
        p = table(["a", "b", "c"], [[8], [9], [10]])
        scores = [AcquisitionScore(s, "pbe", 1) for s in p["structure_ids"]]
        got, trace = select_lcmd(scores, 3, pool_embeddings=p,
            training_embeddings=table(["t"], [[0]]), return_trace=True)
        self.assertEqual([s.structure_id for s in got], ["c", "a", "b"])
        self.assertEqual([s["distance"] for s in trace], [10, 2, 1])
        self.assertEqual([s["cluster_score"] for s in trace], [245, 5, 1])

    def test_existing_center_upgrade_and_zero_distance_fallback(self):
        p = table(["a", "b"], [[0], [1]])
        scores = [AcquisitionScore("a", "r2scan", 100), AcquisitionScore("b", "pbe", 1)]
        got, trace = select_lcmd(scores, 2, pool_embeddings=p,
            training_embeddings=table(["a"], [[0]]), return_trace=True)
        self.assertEqual([s.structure_id for s in got], ["b", "a"])
        self.assertEqual(trace[1]["fallback"], "zero_cluster_scores")

    def test_default_batch_centers_allow_upgrade_and_reset_each_call(self):
        pool = table(["a", "b", "c"], [[0], [1], [3]])
        scores = [AcquisitionScore("a", "r2scan", 100),
                  AcquisitionScore("a", "pbe", 50),
                  AcquisitionScore("b", "pbe", 1), AcquisitionScore("c", "pbe", 1)]
        for _ in range(2):
            got, trace = select_lcmd(scores, 3, pool_embeddings=pool, return_trace=True)
            self.assertEqual([item.query for item in got],
                             [("a", "r2scan"), ("c", "pbe"), ("b", "pbe")])
            self.assertEqual(trace[0]["fallback"], "no_centers")
            self.assertIsNone(trace[0]["center_id"])
            self.assertIsNone(trace[0]["distance"])
            self.assertEqual(trace[1]["center_id"], "a")
            self.assertEqual(trace[1]["distance"], 3)
        explicit_empty = select_lcmd(scores, 3, pool_embeddings=pool,
                                    training_embeddings=table([], np.empty((0, 1))))
        self.assertEqual(got, explicit_empty)

    def test_empty_centers_zero_scores_ties_and_validation(self):
        empty = table([], np.empty((0, 1)))
        scores = [AcquisitionScore(s, "pbe", 0) for s in ["c", "b", "a"]]
        got = select_lcmd(scores, 5, pool_embeddings=self.pool, training_embeddings=empty)
        self.assertEqual([s.structure_id for s in got], ["a", "b", "c"])
        self.assertEqual(self.run_selection(scores, 0), [])
        self.assertEqual(self.run_selection([], 3), [])
        for k in [-1, 1.5, True]:
            with self.assertRaises(ValueError): self.run_selection(scores, k)
        for bad in [table(["a", "a"], [[0], [1]]), table(["a"], [[np.nan]]), table(["a"], [[0, 1]])]:
            with self.assertRaises(ValueError):
                select_lcmd(scores, 1, pool_embeddings=bad, training_embeddings=self.train)
        with self.assertRaises(ValueError):
            select_lcmd(scores, 1, pool_embeddings=self.pool, training_embeddings=table(["a"], [[9]]))

    def test_incremental_selection_matches_recomputed_reference(self):
        rng = np.random.default_rng(123)
        x, centers = rng.normal(size=(20, 5)), rng.normal(size=(3, 5))
        weights = rng.uniform(.2, 2, 20)
        ids = [f"s{i:02d}" for i in range(20)]
        scores = [AcquisitionScore(s, "pbe", w) for s, w in zip(ids, weights)]
        for wc in (False, True):
            for wp in (False, True):
                remaining, c, expected = list(range(20)), centers.copy(), []
                for _ in range(8):
                    distances = ((x[remaining, None] - c[None])**2).sum(axis=2)
                    groups = distances.argmin(axis=1)
                    d2 = distances.min(axis=1)
                    totals = [sum((weights[i] if wc else 1)*d2[j]
                                  for j, i in enumerate(remaining) if groups[j] == z)
                              for z in range(len(c))]
                    group = int(np.argmax(totals))
                    positions = [j for j in range(len(remaining)) if groups[j] == group]
                    chosen = max(positions, key=lambda j: ((weights[remaining[j]] if wp else 1)*d2[j], weights[remaining[j]]))
                    index = remaining.pop(chosen)
                    expected.append(ids[index]); c = np.vstack([c, x[index]])
                actual = select_lcmd(scores, 8, pool_embeddings=table(ids, x),
                    training_embeddings=table(["t0", "t1", "t2"], centers),
                    weight_clusters=wc, weight_points=wp)
                self.assertEqual([s.structure_id for s in actual], expected)
                shifted = select_lcmd(scores, 8, pool_embeddings=table(ids, 7*x+3),
                    training_embeddings=table(["t0", "t1", "t2"], 7*centers+3),
                    weight_clusters=wc, weight_points=wp)
                self.assertEqual(actual, shifted)


if __name__ == "__main__": unittest.main()
