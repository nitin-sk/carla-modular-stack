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


def test_agent_config_arg_uses_last_save_name():
    # The leaderboard appends "+<save_name>" for every route and never resets it.
    from core.config import parse_agent_config_arg

    assert parse_agent_config_arg("configs/b0.yaml") == ("configs/b0.yaml", "")
    assert parse_agent_config_arg("configs/b0.yaml+RouteScenario_1_rep0_x") == ("configs/b0.yaml", "RouteScenario_1_rep0_x")
    assert parse_agent_config_arg("cfg.yaml+RouteScenario_1_rep0_a+RouteScenario_2_rep0_b") == (
        "cfg.yaml", "RouteScenario_2_rep0_b")
    assert parse_agent_config_arg("none+RouteScenario_7_rep0_a+RouteScenario_9_rep0_b")[1].split("_")[1] == "9"
