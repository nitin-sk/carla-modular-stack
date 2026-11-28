"""Run configuration: one YAML per experiment (configs/b0.yaml … b5.yaml).

Each component is `{type: <registry name>, params: {...}}`. Params go into a dataclass with
`cls(**params)`, so a typo such as `lookahed_gain` fails loudly at setup instead of silently
using the default. A silent default is the worst kind of bug in an ablation study.

Every config MUST declare `privileged:` (D-008, D-015): the simulator-truth inputs the run uses.
It's copied into each results folder and printed as a label on every results table (eval/analyze.py),
so a privileged run can never be shown next to sensor-only baselines without saying so.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# Vocabulary of privileged inputs → human-readable label text.
PRIVILEGED = {
    "gt_ego_pose": "exact ego pose from the simulator (D-008)",
    "dense_route": "dense 1 m route (D-007)",
    "speed_limit": "posted speed limit from the simulator",
    "oracle_bev": "oracle BEV from simulator ground truth",
    "hd_map": "HD map from the simulator (map channels, stop lines, lane-following prediction; D-051)",
}


@dataclass
class ComponentConfig:
    type: str = "none"
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentConfig:
    name: str
    privileged: list[str]  # required; [] means "sensor-only"
    seed: int = 0
    bev: ComponentConfig = field(default_factory=ComponentConfig)
    planner: ComponentConfig = field(default_factory=ComponentConfig)
    safety: ComponentConfig = field(default_factory=ComponentConfig)
    controller: ComponentConfig = field(default_factory=ComponentConfig)
    vehicle_fallback: dict[str, float] = field(default_factory=dict)  # used if CARLA geometry looks wrong
    log_every_tick: bool = True
    # Fixed real-time budget per tick [ms]; 0 = off. When > 0, run_step waits until this much wall time has passed
    # since the tick started, so every configuration spends the same real time per tick (D-031: on large maps,
    # agent wall time per tick changes scenario outcomes). Actual compute time and overruns are logged per tick.
    tick_budget_ms: float = 0.0
    # Phase 4 data collection (D-051): perception/collect_data.CollectConfig params; None = off (B0-B3 unchanged)
    collect: dict[str, Any] | None = None

    def __post_init__(self):
        unknown = set(self.privileged) - set(PRIVILEGED)
        if unknown:
            raise ValueError(f"unknown privileged inputs {sorted(unknown)}; allowed: {sorted(PRIVILEGED)}")
        # Consistency: an oracle BEV provider IS a privileged input, so it must be declared.
        if self.bev.type == "oracle" and "oracle_bev" not in self.privileged:
            raise ValueError("bev.type is 'oracle' but 'oracle_bev' is not declared in `privileged`")


def privileged_label(privileged: list[str] | None) -> str:
    """One-line label that must accompany every results table."""
    if privileged is None:
        return "⚠ Privileged inputs UNKNOWN (no config declaration found). Do not report."
    if not privileged:
        return "Sensor-only (no privileged inputs)."
    items = "; ".join(PRIVILEGED[p] for p in privileged)
    return (f"**PRIVILEGED:** {items}. Not comparable to sensor-only Bench2Drive baselines "
            f"without this label.")


def parse_agent_config_arg(arg: str) -> tuple[str, str]:
    """Split the string the leaderboard passes to `agent.setup()` into (config path, save name).

    Gotcha (Bench2Drive leaderboard_evaluator.py:363): `args.agent_config = args.agent_config + '+' + save_name`
    runs for EVERY route and mutates args, so route k receives "<config>+<save_1>+…+<save_k>". The config is
    the first segment and the CURRENT route's save name is the LAST one. (Taking the text after the first
    '+' made every route after the first reuse route 1's name: found by the run_matrix plumbing test.)
    """
    parts = arg.split("+")
    return parts[0], (parts[-1] if len(parts) > 1 else "")


def load_config(path: str | Path) -> AgentConfig:
    raw = yaml.safe_load(Path(path).read_text())
    if not isinstance(raw, dict) or "name" not in raw:
        raise ValueError(f"{path}: expected a mapping with at least `name`")
    if "privileged" not in raw:
        raise ValueError(f"{path}: must declare `privileged:` (list of {sorted(PRIVILEGED)}, or [] for sensor-only)")
    comps = {k: ComponentConfig(**raw.pop(k)) for k in ("bev", "planner", "safety", "controller") if k in raw}
    return AgentConfig(**raw, **comps)


def build_params(cls: type, params: dict[str, Any], where: str):
    """Instantiate a params dataclass, turning unknown keys into a clear error."""
    try:
        return cls(**params)
    except TypeError as e:
        raise ValueError(f"bad params for {where} ({cls.__name__}): {e}") from e
