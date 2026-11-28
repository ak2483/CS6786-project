"""Read existing runs without training or depending on a particular data adapter."""

import copy
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from .contracts import LabelProvider
from .data.records import FIDELITIES
from .models import Ensemble, ModelConfig, load_member
from .training.config import TrainingConfig, resolve_device


@dataclass
class LoadedRun:
    directory: Path
    checkpoint_dir: Path
    ensemble: Ensemble
    model_config: ModelConfig
    training_config: TrainingConfig
    settings: dict
    member_metadata: list[dict]
    oracle_state: dict | None
    device: str

    def restore_oracle(self, factory: Callable[..., LabelProvider]) -> LabelProvider:
        """Inject e.g. benchmark.make_oracle; no benchmark import in this package."""
        if self.oracle_state is None:
            raise ValueError("Run has no saved oracle state")
        state = copy.deepcopy(self.oracle_state)
        run_id = state.get("context", {}).get("run_id", self.settings.get("run_id"))
        if run_id is None:
            raise ValueError("Saved oracle state has no initial run ID")
        if "cost_model" in state:
            from .active_learning.costs import CostModel
            oracle = factory(run_id=run_id, cost_model=CostModel(**{key: value for key, value in state["cost_model"].items()
                                                      if key in {f.name for f in fields(CostModel)}}),
                             budget=state["budget"], initialize_seed=False)
        else:
            oracle = factory(run_id=run_id, r2scan_cost=state["costs"]["r2scan"],
                             budget=state["budget"], initialize_seed=False)
        oracle.restore_state(state)
        return oracle


def load_run(directory, *, device="auto") -> LoadedRun:
    """Load tutorial or CLI run formats. No writes, label queries or optimizer resume.

    Tutorial: settings.json, oracle_state.json, checkpoints/ensemble.json.
    Active learning round: parent config.json, state.json, ensemble.json.
    Legacy CLI: training_report.json (config + oracle_state), ensemble.json.
    Keep the entire run directory together when moving it to another machine.
    """
    directory = Path(directory).expanduser().resolve()
    report_path = directory / "training_report.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    settings_path = directory / "settings.json"
    settings = json.loads(settings_path.read_text()) if settings_path.exists() else report.get("config")
    if settings is None and (directory / "state.json").is_file():
        settings = json.loads((directory.parent / "config.json").read_text())
    if settings is None:
        raise FileNotFoundError(f"No saved run configuration in {directory}")
    state_path = directory / "oracle_state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else report.get("oracle_state")
    if (directory / "state.json").is_file():
        state = json.loads((directory / "state.json").read_text())["oracle_state"]
    checkpoint_dir = directory / "checkpoints"
    if not (checkpoint_dir / "ensemble.json").exists():
        checkpoint_dir = directory
    manifest = json.loads((checkpoint_dir / "ensemble.json").read_text())
    if manifest.get("format") != "mfip-ensemble-v1" or manifest["fidelities"] != list(FIDELITIES):
        raise ValueError("Unsupported ensemble format or fidelity ordering")
    paths = [(checkpoint_dir / name).resolve() for name in manifest["members"]]
    if len(set(paths)) != len(paths) or any(not p.is_relative_to(checkpoint_dir) for p in paths):
        raise ValueError("Checkpoint members must be distinct files inside the checkpoint directory")
    resolved = resolve_device(device)
    loaded = [load_member(p, device=resolved) for p in paths]
    ensemble = Ensemble([model for model, _ in loaded])
    metadata = [info for _, info in loaded]
    config = ModelConfig(**settings["model"])
    if any(asdict(m.config) != asdict(config) for m in ensemble.members):
        raise ValueError("Saved settings and checkpoint model configurations disagree")
    seeds = [m.initialization_seed for m in ensemble.members]
    for expected in (manifest.get("seeds"), settings.get("member_seeds"),
                     settings.get("training", {}).get("member_seeds")):
        if expected is not None and list(expected) != seeds:
            raise ValueError("Saved settings and checkpoint seeds disagree")
    if state is not None:
        context_run = state.get("context", {}).get("run_id")
        if context_run is not None and context_run != settings.get("run_id"):
            raise ValueError("Saved settings and oracle run IDs disagree")
        revealed = {(r["structure_id"], r["fidelity"]) for r in state["ledger"]}
        for info in metadata:
            if not {tuple(q) for q in info.get("training_queries", [])} <= revealed:
                raise ValueError("Checkpoint was trained on labels absent from the saved oracle state")
    return LoadedRun(directory, checkpoint_dir, ensemble, config,
                     TrainingConfig(**settings["training"]), settings, metadata, state, resolved)
