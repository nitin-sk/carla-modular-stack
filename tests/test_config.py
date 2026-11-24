"""Tests for core/config.py and that configs/b0.yaml builds the real components."""

from pathlib import Path

import pytest

from control.pp_pid import PPPIDConfig
from core.config import build_params, load_config
from planning.route_follow import RouteFollowConfig

ROOT = Path(__file__).resolve().parents[1]


def test_b0_yaml_builds():
    cfg = load_config(ROOT / "configs/b0.yaml")
    assert cfg.name == "b0" and cfg.planner.type == "route_follow" and cfg.controller.type == "pp_pid"
    assert cfg.bev.type == "none" and cfg.safety.type == "none"
    pc = build_params(RouteFollowConfig, cfg.planner.params, "planner")
    cc = build_params(PPPIDConfig, cfg.controller.params, "controller")
    assert pc.a_lat_max == 2.0 and cc.pid.kp == 0.25  # nested pid dict became a PIDConfig


def test_typo_in_params_fails_loudly():
    with pytest.raises(ValueError, match="lookahed_gain"):
        build_params(PPPIDConfig, {"lookahed_gain": 1.0}, "controller")


def test_missing_name_rejected(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("planner: {type: route_follow}\n")
    with pytest.raises(ValueError):
        load_config(p)
