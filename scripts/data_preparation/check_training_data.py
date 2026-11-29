"""Exercise seeds, pool queries, state replay and batches; do not train a model."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from data.interface import Benchmark, collate_records


def main():
    (ROOT / "reports").mkdir(parents=True, exist_ok=True)
    benchmark = Benchmark(ROOT, dataset_name="altan_dataset_original")
    checks = []
    for run in benchmark.seeds["runs"]:
        for ratio in [2, 5, 10]:
            oracle = benchmark.make_oracle(run["run_id"], r2scan_cost=ratio)
            assert oracle.revealed_label_count == 200
            assert oracle.cumulative_cost == 100 * (1 + ratio)
            assert len(oracle.eligible_queries()) == 1747 * 2 - 200
            records = oracle.training_records()
            batch = collate_records(records)
            assert batch["energy_mask"].all() and batch["force_mask"].all()
            for i, record in enumerate(records):
                start, stop = batch["atom_ptr"][i:i + 2]
                np.testing.assert_array_equal(batch["forces"][start:stop], record["forces"])
                np.testing.assert_array_equal(batch["positions"][start:stop], record["positions"])
                assert batch["energy"][i] == record["energy"]
            before = oracle.cumulative_cost
            sid = next(sid for sid, f in oracle.eligible_queries() if f == "pbe")
            oracle.query(sid, "pbe")
            oracle.query(sid, "r2scan")
            oracle.query(sid, "pbe")  # Previously revealed labels cost nothing.
            assert oracle.cumulative_cost == before + 1 + ratio
            restored = benchmark.make_oracle(run["run_id"], r2scan_cost=ratio, initialize_seed=False)
            restored.restore_state(oracle.state_dict())
            assert restored.training_records() == oracle.training_records()
            for split in ["validation", "test"]:
                try:
                    oracle.query(benchmark.splits["splits"][split][0], "r2scan")
                except ValueError:
                    pass
                else:
                    raise AssertionError("A held-out label was exposed")
            missing = deepcopy(records[0])
            missing.pop("energy")
            missing.pop("forces")
            masked = collate_records([missing])
            assert not masked["energy_mask"].any() and not masked["force_mask"].any()
            checks.append({"run_id": run["run_id"], "r2scan_cost": ratio,
                "seed_structure_count": 100, "seed_label_count": 200,
                "seed_cost": before, "cost_after_pbe_then_r2scan_upgrade": oracle.cumulative_cost,
                "seed_batch_records": len(records), "seed_batch_atoms": int(batch["atom_ptr"][-1]),
                "state_replay_verified": True, "held_out_queries_rejected": True,
                "atom_and_force_order_preserved": True, "missing_label_masks_verified": True})
    summary = {"checks": checks, "test_labels_read": False, "validation_labels_read": False,
               "normalization_fitted": False, "model_trained": False,
               "pending": "This audit covers original data and oracle semantics; model smoke checks are separate."}
    path = ROOT / "reports/training_data_checks.json"
    path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(f"Passed {len(checks)} run/cost scenarios; results: {path}")


if __name__ == "__main__":
    main()
