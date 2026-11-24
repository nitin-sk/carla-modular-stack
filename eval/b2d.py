"""Helpers for Bench2Drive route files and official metric definitions.

The scenario → ability table is imported at runtime from Bench2Drive's own
`tools/ability_benchmark.py` (pinned commit, see eval/run_b2d.sh provenance) instead of being
copied, so our analysis can never drift from the official definition (and we don't vendor
their CC-BY-NC-ND code, D-005).
"""

from __future__ import annotations

import importlib.util
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

B2D_ROOT = Path(os.environ.get("B2D_ROOT", Path.home() / "av/Bench2Drive"))
EVAL_ROUTES = B2D_ROOT / "leaderboard/data/bench2drive_0.0.4_val.xml"  # official v0.0.4 220-route set
N_OFFICIAL = 220


@dataclass(frozen=True)
class RouteInfo:
    id: str
    town: str
    scenario: str  # type of the (single) scenario on the route


def load_routes(xml_path: str | Path = EVAL_ROUTES) -> list[RouteInfo]:
    root = ET.parse(xml_path).getroot()
    out = []
    for r in root.findall("route"):
        # The official ability tool uses the FIRST scenario only; every v0.0.4 route has exactly one.
        sc = r.find("scenarios").find("scenario").get("type")
        out.append(RouteInfo(id=r.get("id"), town=r.get("town"), scenario=sc))
    return out


@lru_cache(maxsize=1)
def _ability_module():
    path = B2D_ROOT / "tools/ability_benchmark.py"
    spec = importlib.util.spec_from_file_location("b2d_ability_benchmark", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # imports carla + agents (available in env `av`)
    return mod


def official_ability_map() -> dict[str, list[str]]:
    """{ability: [scenario types]} exactly as Bench2Drive's ability_benchmark.py defines it."""
    return {k: list(v) for k, v in _ability_module().Ability.items()}


def abilities_of(scenario: str) -> list[str]:
    return [a for a, scs in official_ability_map().items() if scenario in scs]
