"""Run configuration: one YAML per experiment (configs/b0.yaml … b5.yaml).

Each component is `{type: <registry name>, params: {...}}`. Params go into a dataclass with
`cls(**params)`, so a typo such as `lookahed_gain` fails loudly at setup instead of silently
using the default. A silent default is the worst kind of bug in an ablation study.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ComponentConfig:
    type: str = "none"
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentConfig:
    name: str
    seed: int = 0
    bev: ComponentConfig = field(default_factory=ComponentConfig)
    planner: ComponentConfig = field(default_factory=ComponentConfig)
    safety: ComponentConfig = field(default_factory=ComponentConfig)
    controller: ComponentConfig = field(default_factory=ComponentConfig)
    vehicle_fallback: dict[str, float] = field(default_factory=dict)  # used if CARLA geometry looks wrong
    log_every_tick: bool = True


def load_config(path: str | Path) -> AgentConfig:
    raw = yaml.safe_load(Path(path).read_text())
    if not isinstance(raw, dict) or "name" not in raw:
        raise ValueError(f"{path}: expected a mapping with at least `name`")
    comps = {k: ComponentConfig(**raw.pop(k)) for k in ("bev", "planner", "safety", "controller") if k in raw}
    return AgentConfig(**raw, **comps)


def build_params(cls: type, params: dict[str, Any], where: str):
    """Instantiate a params dataclass, turning unknown keys into a clear error."""
    try:
        return cls(**params)
    except TypeError as e:
        raise ValueError(f"bad params for {where} ({cls.__name__}): {e}") from e
