"""Framework-independent MatPES data views and a retrospective label oracle.

Pass pool geometries and the LabelOracle to acquisition/training code. Keep the
Benchmark evaluation methods in the experiment driver. This is logical access
separation for a reproducible experiment, not a security boundary against code
that deliberately opens the shared reference files.
"""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from mfip.active_learning.costs import CostModel

ROOT = Path(__file__).resolve().parents[1]
FIDELITIES = ("pbe", "r2scan")


def _json(path):
    return json.loads(Path(path).read_text())


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _jsonl(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream]


class Benchmark:
    def __init__(self, root=ROOT, *, dataset_name="altan_dataset_screened"):
        self.root = Path(root)
        self.dataset_dir = self.root / "data" / dataset_name
        if not (self.dataset_dir / "paired_oracle.jsonl").is_file():
            raise FileNotFoundError(f"Dataset missing: {self.dataset_dir}. See docs/data.md for the versioned datasets included in this repository.")
        self.splits = _json(self.dataset_dir / "split_manifest.json")
        self.curation = _json(self.dataset_dir / "curation_groups.json")
        self.seeds = _json(self.dataset_dir / "seed_manifest.json")
        self._stores = _json(self.dataset_dir / "label_store_manifest.json")
        self._rows = {r["structure_id"]: r for r in _jsonl(self.dataset_dir / "structures.jsonl")}
        for key, path in [("structures", self.dataset_dir / "structures.jsonl"),
                          ("curation_groups", self.dataset_dir / "curation_groups.json")]:
            if _hash(path) != self.splits["input_sha256"][key]:
                raise ValueError(f"Frozen split input changed: {key}")
        if _hash(self.dataset_dir / "split_manifest.json") != self.seeds["input_sha256"]["split_manifest"]:
            raise ValueError("Seed manifest belongs to a different split")
        seen, parent_splits, group_splits = set(), {}, {}
        for split, ids in self.splits["splits"].items():
            if split not in ("acquisition_pool", "validation", "test") or len(ids) != len(set(ids)) or seen.intersection(ids):
                raise ValueError("Invalid/overlapping split assignments")
            seen.update(ids)
            for sid in ids:
                row = self._rows[sid]
                if any(key in row for key in ["labels", "energy", "forces"]):
                    raise ValueError("A geometry-only record contains labels")
                parent = row["parent_id"]
                group = self.curation["parent_to_group"][parent]
                if parent_splits.setdefault(parent, split) != split or group_splits.setdefault(group, split) != split:
                    raise ValueError("Parent or curation group crosses split boundaries")
                if self.splits["group_to_split"][group] != split:
                    raise ValueError("Structure/group assignment mismatch")
        if seen != self._rows.keys() - set(self.curation["excluded_structure_ids"]):
            raise ValueError("Split coverage is incomplete")
        summary = _json(self.dataset_dir / "curation_summary.json")
        # Frozen metadata can retain the historical directory name; use the
        # artifact name, not that historical path, to identify the checksum.
        oracle_hashes = [digest for name, digest in summary["input_sha256"].items()
                         if Path(name).name == "paired_oracle.jsonl"]
        if len(oracle_hashes) != 1:
            raise ValueError("Curation summary must identify one canonical oracle hash")
        self._expected_oracle_hash = oracle_hashes[0]
        if (self._stores["split_manifest_sha256"] != _hash(self.dataset_dir / "split_manifest.json")
                or self._stores["canonical_oracle_sha256"] != self._expected_oracle_hash):
            raise ValueError("Partitioned labels belong to a different benchmark or split")

    def geometries(self, split="acquisition_pool"):
        return [deepcopy(self._rows[sid]) for sid in self.splits["splits"][split]]

    def _labels(self, split):
        store = self._stores["stores"][split]
        # Resolve the label store inside the selected dataset version.
        # The manifest's original prefix is provenance, not an on-disk root.
        suffix = ("labels", f"{split}.jsonl")
        if Path(store["path"]).parts[-2:] != suffix:
            raise ValueError("Unexpected partitioned label-store path")
        path = self.dataset_dir.joinpath(*suffix)
        if _hash(path) != store["sha256"]:
            raise ValueError("Partitioned reference labels changed")
        records = _jsonl(path)
        labels = {r["structure_id"]: r["labels"] for r in records}
        if len(labels) != len(records) or set(labels) != set(self.splits["splits"][split]):
            raise ValueError("Partitioned labels do not match the frozen split")
        return labels

    def make_oracle(self, run_id="run_0", r2scan_cost=None, budget=None, initialize_seed=True, *, cost_model=None):
        runs = [run for run in self.seeds["runs"] if run["run_id"] == run_id]
        if len(runs) != 1:
            raise ValueError(f"Unknown or duplicated run: {run_id}")
        run = runs[0]
        rows = self.geometries("acquisition_pool")
        labels = self._labels("acquisition_pool")
        pool_labels = {r["structure_id"]: labels[r["structure_id"]] for r in rows}
        oracle = LabelOracle(rows, pool_labels, r2scan_cost=r2scan_cost, budget=budget, cost_model=cost_model,
            context={"run_id": run_id,
                     "split_manifest_sha256": _hash(self.dataset_dir / "split_manifest.json"),
                     "seed_manifest_sha256": _hash(self.dataset_dir / "seed_manifest.json")})
        if initialize_seed:
            oracle.query_batch([(sid, f) for sid in run["structure_ids"] for f in run["initial_fidelities"]])
        return oracle

    def _evaluation_records(self, split):
        labels = self._labels(split)
        return [dict(row, fidelity=f, energy=labels[row["structure_id"]][f]["energy"],
                     forces=deepcopy(labels[row["structure_id"]][f]["forces"]))
                for row in self.geometries(split) for f in FIDELITIES]

    def validation_records(self):
        """For model selection/calibration; never supplied to acquisition."""
        return self._evaluation_records("validation")

    def final_test_records(self):
        """Call only for final evaluation after choices are frozen."""
        return self._evaluation_records("test")


class LabelOracle:
    def __init__(self, geometries, labels, r2scan_cost=None, budget=None, context=None, *, cost_model=None):
        if cost_model is not None and r2scan_cost is not None:
            raise ValueError("Pass cost_model or legacy r2scan_cost, not both")
        if cost_model is None:
            cost_model = (CostModel() if r2scan_cost is None else
                          CostModel(method="fidelity_only", r2scan_cost=r2scan_cost))
        if not isinstance(cost_model, CostModel):
            raise TypeError("cost_model must be a CostModel")
        if budget is not None and (not math.isfinite(budget) or budget < 0):
            raise ValueError("Budget must be finite and nonnegative")
        self._rows = {r["structure_id"]: deepcopy(r) for r in geometries}
        self._labels = {sid: deepcopy(labels[sid]) for sid in self._rows}
        self._cost_model = cost_model
        # Geometry-only cost cache; the same frozen model is exposed for scoring.
        self._query_costs = {(sid, f): cost_model(row, f)
                             for sid, row in self._rows.items() for f in FIDELITIES}
        self._budget = budget
        self._revealed = set()
        self._ledger = []
        self._cost = 0
        self._context = deepcopy(context) if context is not None else {}
        self._fingerprints = {
            "pool_geometry": hashlib.sha256(json.dumps(self._rows, sort_keys=True, allow_nan=False).encode()).hexdigest(),
            "pool_labels": hashlib.sha256(json.dumps(self._labels, sort_keys=True, allow_nan=False).encode()).hexdigest()}

    @property
    def cost_model(self):
        return self._cost_model

    @property
    def remaining_budget(self):
        return None if self._budget is None else max(0.0, self._budget - self._cost)

    def query_cost(self, structure_id, fidelity):
        """Nominal cost of a new query; repeated revealed queries are not charged."""
        return self._query_costs[(structure_id, fidelity)]

    @property
    def cumulative_cost(self):
        return self._cost

    @property
    def revealed_label_count(self):
        return len(self._revealed)

    def geometries(self):
        return [deepcopy(self._rows[sid]) for sid in sorted(self._rows)]

    def eligible_queries(self):
        return [(sid, fidelity) for sid in sorted(self._rows) for fidelity in FIDELITIES
                if (sid, fidelity) not in self._revealed]

    def query(self, structure_id, fidelity):
        return self.query_batch([(structure_id, fidelity)])[0]

    def query_batch(self, queries):
        """Validate the whole batch before reveal; duplicate queries cost zero."""
        queries = list(queries)
        new = []
        for sid, fidelity in queries:
            if sid not in self._rows:
                raise ValueError("Queries must belong to the acquisition pool")
            if fidelity not in FIDELITIES:
                raise ValueError(f"Unknown fidelity: {fidelity}")
            key = (sid, fidelity)
            if key not in self._revealed and key not in new:
                data = self._labels[sid][fidelity]
                forces = np.asarray(data["forces"], dtype=float)
                if not math.isfinite(data["energy"]) or forces.shape != (self._rows[sid]["nsites"], 3) or not np.isfinite(forces).all():
                    raise ValueError("Queried labels are incomplete or nonfinite")
                new.append(key)
        additional_cost = sum(self._query_costs[key] for key in new)
        if self._budget is not None and self._cost + additional_cost > self._budget:
            raise ValueError("Batch exceeds the cumulative labeling budget")
        for sid, fidelity in new:
            cost = self._query_costs[(sid, fidelity)]
            self._cost += cost
            self._revealed.add((sid, fidelity))
            self._ledger.append({"sequence": len(self._ledger), "structure_id": sid,
                "fidelity": fidelity, "cost": cost, "cumulative_cost": self._cost})
        return [self._record(sid, f) for sid, f in queries]

    def _record(self, sid, fidelity):
        if (sid, fidelity) not in self._revealed:
            raise ValueError("Label has not been revealed")
        label = self._labels[sid][fidelity]
        return dict(deepcopy(self._rows[sid]), fidelity=fidelity,
                    energy=float(label["energy"]), forces=deepcopy(label["forces"]))

    def training_records(self):
        return [self._record(sid, f) for sid, f in sorted(self._revealed)]

    def state_dict(self):
        """Serializable reveal history; contains no hidden energies or forces."""
        return {"cost_model": self.cost_model.to_dict(), "budget": self._budget,
                "cumulative_cost": self._cost, "ledger": deepcopy(self._ledger),
                "input_sha256": dict(self._fingerprints), "context": deepcopy(self._context)}

    def save_state(self, path):
        Path(path).write_text(json.dumps(self.state_dict(), indent=2, sort_keys=True) + "\n")

    def restore_state(self, state):
        """Replay a saved history into a new, empty oracle with the same costs."""
        if (self._revealed or state.get("cost_model") != self.cost_model.to_dict() or state["budget"] != self._budget
                or state["input_sha256"] != self._fingerprints or state["context"] != self._context):
            raise ValueError("Restore requires an empty oracle with identical cost settings")
        queries = [(e["structure_id"], e["fidelity"]) for e in state["ledger"]]
        # Replay into a separate instance first, so invalid state cannot partly
        # mutate the target oracle.
        candidate = LabelOracle(self.geometries(), self._labels,
                                budget=self._budget, context=self._context, cost_model=self.cost_model)
        candidate.query_batch(queries)
        if candidate.state_dict() != state:
            raise ValueError("Saved cost ledger is inconsistent")
        self._revealed, self._ledger, self._cost = candidate._revealed, candidate._ledger, candidate._cost


def collate_records(records):
    """Batch raw periodic structures using NumPy; preserve all atom ordering.

    One record per structure–fidelity pair. Missing energy/force labels have
    explicit false masks and zero placeholders. These placeholders must never
    enter the loss. Energies remain total eV, coordinates Å, forces eV/Å.
    Build model-specific periodic neighbor graphs downstream.
    """
    records = list(records)
    if not records:
        raise ValueError("Cannot batch an empty list")
    sizes = [int(r["nsites"]) for r in records]
    ptr = np.r_[0, np.cumsum(sizes)]
    energies, energy_mask, forces, force_mask = [], [], [], []
    for row, n in zip(records, sizes):
        if n < 1 or len(row["atomic_numbers"]) != n or np.asarray(row["positions"]).shape != (n, 3):
            raise ValueError("Invalid geometry dimensions")
        if np.asarray(row["cell"]).shape != (3, 3) or len(row["pbc"]) != 3:
            raise ValueError("Invalid periodic cell or PBC dimensions")
        if not np.isfinite(row["positions"]).all() or not np.isfinite(row["cell"]).all():
            raise ValueError("Nonfinite geometry")
        if row.get("fidelity") not in FIDELITIES:
            raise ValueError("Each training record needs a valid fidelity")
        observed_e, observed_f = row.get("energy") is not None, row.get("forces") is not None
        energy = float(row["energy"]) if observed_e else 0.0
        force = np.asarray(row["forces"], dtype=float) if observed_f else np.zeros((n, 3))
        if not math.isfinite(energy) or force.shape != (n, 3) or not np.isfinite(force).all():
            raise ValueError("Invalid labels")
        energies.append(energy)
        energy_mask.append(observed_e)
        forces.append(force)
        force_mask.extend([observed_f] * n)
    return {"structure_ids": [r["structure_id"] for r in records],
        "atomic_numbers": np.concatenate([np.asarray(r["atomic_numbers"], dtype=np.int64) for r in records]),
        "positions": np.concatenate([np.asarray(r["positions"], dtype=float) for r in records]),
        "cell": np.asarray([r["cell"] for r in records], dtype=float),
        "pbc": np.asarray([r["pbc"] for r in records], dtype=bool),
        "atom_ptr": ptr.astype(np.int64), "atom_batch": np.repeat(np.arange(len(records)), sizes),
        "fidelity": np.asarray([FIDELITIES.index(r["fidelity"]) for r in records], dtype=np.int64),
        "energy": np.asarray(energies), "energy_mask": np.asarray(energy_mask, dtype=bool),
        "forces": np.concatenate(forces), "force_mask": np.asarray(force_mask, dtype=bool)}
