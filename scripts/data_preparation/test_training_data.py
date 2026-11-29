from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import numpy as np

from prepare_seeds import sample_seed
from prepare_splits import ROOT, assign_groups, largest_remainder, read_json, validate_manifest
from data.interface import Benchmark, LabelOracle, collate_records


class FrozenDataChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (ROOT / "data/altan_dataset_original/structures.jsonl").open() as stream:
            cls.rows = [json.loads(line) for line in stream]
        cls.curation = read_json(ROOT / "data/altan_dataset_original/curation_groups.json")
        cls.split = read_json(ROOT / "data/altan_dataset_original/split_manifest.json")
        cls.seeds = read_json(ROOT / "data/altan_dataset_original/seed_manifest.json")

    def test_frozen_split_has_no_parent_or_geometry_group_leakage(self):
        counts = validate_manifest(self.rows, self.curation, self.split)
        self.assertTrue(all(len(v) == 15 for v in counts.values()))
        self.assertEqual(sum(len(ids) for ids in self.split["splits"].values()), 2496)
        # The persisted grouping decisions are sufficient; diagnostic reports
        # are optional generated outputs and are absent in a fresh checkout.
        for group in self.curation["merged_groups"]:
            assigned = {self.curation["parent_to_group"][parent]
                        for parent in group["parent_ids"]}
            self.assertEqual(assigned, {group["group_id"]})
            self.assertIn(group["group_id"], self.split["group_to_split"])

    def test_tampered_split_is_rejected(self):
        tampered = deepcopy(self.split)
        tampered["splits"]["test"].append(tampered["splits"]["acquisition_pool"][0])
        with self.assertRaises(ValueError):
            validate_manifest(self.rows, self.curation, tampered)

    def test_seeds_are_reproducible_geometry_only_and_pool_only(self):
        altered = deepcopy(self.rows)
        for row in altered:
            row["energy"] = float("nan")  # Selection must ignore target data.
        pool = set(self.split["splits"]["acquisition_pool"])
        selected = []
        for run in self.seeds["runs"]:
            expected = run["structure_ids"]
            self.assertEqual(sample_seed(altered, self.curation, self.split, 100, run["random_seed"]), expected)
            self.assertEqual(len(set(expected)), 100)
            self.assertTrue(set(expected) <= pool)
            selected.append(tuple(expected))
        self.assertEqual(len(set(selected)), 3)

    def test_small_group_solver_obeys_constraints(self):
        rows, mapping = [], {}
        for system in ["a", "b"]:
            for group_index, size in enumerate([4, 3, 2, 1, 1, 1, 1]):
                parent = f"{system}_{group_index}"
                mapping[parent] = parent
                rows.extend({"structure_id": f"{parent}_{j}", "parent_id": parent,
                             "chemical_system": system} for j in range(size))
        policy = read_json(ROOT / "scripts/data_preparation/configs/split_policy.json")
        manifest, _ = assign_groups(rows, {"excluded_structure_ids": [], "parent_to_group": mapping}, policy)
        self.assertEqual({s: len(ids) for s, ids in manifest["splits"].items()},
                         largest_remainder(len(rows), policy["ratios"]))

    def test_geometry_access_does_not_read_reference_labels(self):
        benchmark = Benchmark(dataset_name="altan_dataset_original")
        with patch.object(benchmark, "_labels", side_effect=AssertionError("Hidden labels read")):
            records = benchmark.geometries()
        self.assertEqual(len(records), 1747)
        self.assertTrue(all("labels" not in row and "energy" not in row for row in records))

    def test_oracle_cannot_query_held_out_structures(self):
        benchmark = Benchmark(dataset_name="altan_dataset_original")
        oracle = benchmark.make_oracle(initialize_seed=False)
        for split in ["validation", "test"]:
            with self.assertRaises(ValueError):
                oracle.query(benchmark.splits["splits"][split][0], "r2scan")
        self.assertEqual(oracle.cumulative_cost, 0)

    def test_acquisition_only_loads_pool_label_store(self):
        benchmark = Benchmark(dataset_name="altan_dataset_original")
        original = benchmark._labels
        def guarded(partition):
            self.assertEqual(partition, "acquisition_pool")
            return original(partition)
        with patch.object(benchmark, "_labels", side_effect=guarded) as loader:
            oracle = benchmark.make_oracle()
        loader.assert_called_once_with("acquisition_pool")
        self.assertEqual(oracle.revealed_label_count, 200)

    def test_partitioned_labels_equal_canonical_labels(self):
        with (ROOT / "data/altan_dataset_original/paired_oracle.jsonl").open() as stream:
            canonical = {r["structure_id"]: r["labels"] for r in map(json.loads, stream)}
        benchmark = Benchmark(dataset_name="altan_dataset_original")
        for partition in ["acquisition_pool", "validation", "test"]:
            for sid, labels in benchmark._labels(partition).items():
                self.assertEqual(labels, canonical[sid])


class OracleAndBatchChecks(unittest.TestCase):
    def setUp(self):
        self.rows = [{"structure_id": "a", "nsites": 2, "atomic_numbers": [12, 8],
            "positions": [[0., 0., 0.], [1., 1., 1.]], "cell": np.eye(3).tolist(),
            "pbc": [True, True, True]}]
        self.labels = {"a": {"pbe": {"energy": -10., "forces": [[1., 2., 3.], [-1., -2., -3.]]},
                             "r2scan": {"energy": -11., "forces": [[2., 3., 4.], [-2., -3., -4.]]}}}

    def test_query_reveals_only_one_fidelity_and_charges_once(self):
        oracle = LabelOracle(self.rows, self.labels, r2scan_cost=5)
        record = oracle.query("a", "pbe")
        self.assertEqual(record["energy"], -10)
        self.assertNotIn("labels", record)
        record["forces"][0][0] = 999
        self.assertEqual(oracle.query("a", "pbe")["forces"][0][0], 1)
        self.assertEqual(oracle.cumulative_cost, 1)
        self.assertEqual(oracle.eligible_queries(), [("a", "r2scan")])
        self.assertEqual(len(oracle.training_records()), 1)
        oracle.query("a", "r2scan")
        self.assertEqual(oracle.cumulative_cost, 6)

    def test_invalid_or_overbudget_batches_are_atomic(self):
        oracle = LabelOracle(self.rows, self.labels, r2scan_cost=5, budget=5)
        for queries in [[("a", "pbe"), ("outside_pool", "pbe")],
                        [("a", "pbe"), ("a", "r2scan")], [("a", "unknown")]]:
            with self.assertRaises(ValueError):
                oracle.query_batch(queries)
            self.assertEqual(oracle.cumulative_cost, 0)
            self.assertEqual(oracle.revealed_label_count, 0)

    def test_duplicate_batch_entries_are_not_double_charged(self):
        oracle = LabelOracle(self.rows, self.labels, r2scan_cost=5)
        records = oracle.query_batch([("a", "pbe"), ("a", "pbe")])
        self.assertEqual(len(records), 2)
        self.assertEqual(oracle.cumulative_cost, 1)

    def test_ledger_roundtrip_and_tamper_detection(self):
        oracle = LabelOracle(self.rows, self.labels, r2scan_cost=5)
        oracle.query_batch([("a", "pbe"), ("a", "r2scan")])
        state = oracle.state_dict()
        restored = LabelOracle(self.rows, self.labels, r2scan_cost=5)
        restored.restore_state(state)
        self.assertEqual(restored.training_records(), oracle.training_records())
        self.assertEqual(restored.state_dict(), state)
        tampered = deepcopy(state)
        tampered["cumulative_cost"] += 1
        fresh = LabelOracle(self.rows, self.labels, r2scan_cost=5)
        with self.assertRaises(ValueError):
            fresh.restore_state(tampered)
        self.assertEqual(fresh.revealed_label_count, 0)

    def test_batch_preserves_force_order_and_masks_missing_labels(self):
        oracle = LabelOracle(self.rows, self.labels, r2scan_cost=5)
        observed = oracle.query("a", "pbe")
        unlabeled = dict(self.rows[0], fidelity="r2scan")
        batch = collate_records([observed, unlabeled])
        np.testing.assert_array_equal(batch["atom_ptr"], [0, 2, 4])
        np.testing.assert_array_equal(batch["forces"][:2], self.labels["a"]["pbe"]["forces"])
        np.testing.assert_array_equal(batch["force_mask"], [True, True, False, False])
        np.testing.assert_array_equal(batch["energy_mask"], [True, False])
        np.testing.assert_array_equal(batch["fidelity"], [0, 1])
        np.testing.assert_array_equal(batch["positions"][:2], self.rows[0]["positions"])


if __name__ == "__main__":
    unittest.main()
