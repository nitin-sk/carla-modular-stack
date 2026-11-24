"""Bench2Drive leaderboard entry point for the modular stack.

Lifecycle (docs/concepts/closed_loop_eval.md), per route, on a NEW instance each time:
    __init__ → set_global_plan (before setup!) → setup("<yaml>+<save_name>") → sensors() (1st route only)
    → run_step(input_data, t) every 50 ms → destroy()

Per tick: EgoState → [BEV provider] → Planner → [SafetyLayer] → Controller → carla.VehicleControl.
Which implementation fills each slot comes from the YAML config (configs/b0.yaml …).

Run via eval/run_b2d.sh, which puts Bench2Drive and this repo on PYTHONPATH.
"""

from __future__ import annotations

import math
import os
import time
from pathlib import Path

import carla
import numpy as np
from leaderboard.autoagents.autonomous_agent import AutonomousAgent
from leaderboard.autoagents.autonomous_agent import (
    Track as LBTrack,  # leaderboard track enum, not core.types.Track
)
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider

from control.pp_pid import PPPIDConfig, PurePursuitPID, VehicleGeometry
from core.config import AgentConfig, build_params, load_config, parse_agent_config_arg
from core.logging import TickLogger, write_summary
from core.types import Control, EgoState, Route
from planning.route import build_route
from planning.route_follow import RouteFollowConfig, RouteFollower

DT = 0.05  # the leaderboard runs at 20 Hz

PLANNERS = {"route_follow": (RouteFollower, RouteFollowConfig)}
CONTROLLERS = {"pp_pid": (PurePursuitPID, PPPIDConfig)}


def get_entry_point() -> str:
    return "ModularAgent"


GEOMETRY_RETRY_TICKS = 20  # try reading geometry for the first 1 s before settling on the fallback


def fallback_geometry(fallback: dict[str, float]) -> VehicleGeometry:
    return VehicleGeometry(fallback.get("wheelbase", 2.9), fallback.get("rear_offset", -1.4),
                           math.radians(fallback.get("max_steer_deg", 70.0)))


def vehicle_geometry(actor: carla.Vehicle) -> tuple[VehicleGeometry | None, dict[str, float | str]]:
    """Wheelbase, rear-axle offset and max steer angle from CARLA's physics control (D-011).

    Pitfall we hit: on **large maps** (Town12/13…), when the leaderboard spawns the hero, the engine's
    world origin gets rebased, and physics-control wheel positions come back in that SHIFTED frame
    (observed: wheel = world + (−3000, −1000) m on Town12 route 2091, location-dependent, D-014). So we use only
    shift-invariant quantities, i.e. differences between wheels:
      - wheelbase  = |front-axle midpoint − rear-axle midpoint|
      - rear_offset = −wheelbase / 2 (actor origin assumed at the axle midpoint; measured on Town03,
        where no rebasing happens: true −1.379 m vs −L/2 = −1.430 m, i.e. 5 cm, negligible here).
    Wheel positions are in **centimetres**. Returns (None, raw) if implausible so the caller retries.
    """
    try:
        w = actor.get_physics_control().wheels
        front = np.mean([[w[i].position.x, w[i].position.y] for i in (0, 1)], axis=0) / 100.0
        rear = np.mean([[w[i].position.x, w[i].position.y] for i in (2, 3)], axis=0) / 100.0
        tf = actor.get_transform()
        wheelbase = float(np.linalg.norm(front - rear))
        raw = {"wheelbase": wheelbase, "rear_offset": -wheelbase / 2.0,
               "max_steer": math.radians(float(w[0].max_steer_angle)),
               # diagnostics only: how far the physics frame is shifted from the CARLA world frame
               "frame_shift_m": float(np.linalg.norm((front + rear) / 2 - np.array([tf.location.x, tf.location.y])))}
    except Exception as e:  # noqa: BLE001 - report and let the caller fall back
        return None, {"error": repr(e)}
    ok = 1.5 < raw["wheelbase"] < 5.0 and 0.2 < raw["max_steer"] < 1.6
    return (VehicleGeometry(raw["wheelbase"], raw["rear_offset"], raw["max_steer"]) if ok else None), raw


class ModularAgent(AutonomousAgent):
    # ---- lifecycle -------------------------------------------------------------------------

    def set_global_plan(self, global_plan_gps, global_plan_world_coord):
        # Keep the base class behaviour (sparse ~50 m plan) AND the dense 1 m plan the evaluator
        # traced with GlobalRoutePlanner, which is what we actually follow (D-007).
        super().set_global_plan(global_plan_gps, global_plan_world_coord)
        self._dense_xy = np.array([[tf.location.x, tf.location.y] for tf, _ in global_plan_world_coord])

    def setup(self, path_to_conf_file: str):
        self.track = LBTrack.SENSORS
        # The evaluator appends "+<save_name>" for EVERY route (they pile up); see parse_agent_config_arg.
        conf_path, save_name = parse_agent_config_arg(path_to_conf_file)
        if not conf_path or conf_path == "none":
            raise ValueError("ModularAgent needs a YAML config (eval/run_b2d.sh --config configs/b0.yaml)")
        self.cfg: AgentConfig = load_config(conf_path)
        self.save_name = save_name or time.strftime("route_%Y%m%d_%H%M%S")

        for slot in ("bev", "safety"):
            if getattr(self.cfg, slot).type != "none":
                raise NotImplementedError(f"{slot} type '{getattr(self.cfg, slot).type}' not implemented yet")

        p_cls, p_params = PLANNERS[self.cfg.planner.type]
        self.planner = p_cls(build_params(p_params, self.cfg.planner.params, "planner"))
        self.controller = None  # built on the first tick, once vehicle geometry is readable

        self.route: Route = build_route(self._dense_xy, step=1.0)

        out = Path(os.environ.get("B2D_RESULTS_DIR", "agent_logs"))
        self.log_dir = out / "ticks"
        self.ticks = TickLogger(self.log_dir / f"{self.save_name}.csv") if self.cfg.log_every_tick else None
        self._n = 0
        self._abs_cte: list[float] = []
        self._lat: dict[str, list[float]] = {"planner": [], "controller": [], "total": []}
        self._geom_source = "unset"

    def sensors(self):
        # B0 needs only speed. Every camera costs rendering time (DummyAgent's suite ran at 1.1x real time).
        return [{"type": "sensor.speedometer", "reading_frequency": 20, "id": "SPEED"}]

    def run_step(self, input_data, timestamp):
        t0 = time.perf_counter()
        hero = self.hero_actor
        if self.controller is None:  # first tick: build with fallback geometry, refine below
            self._geom = fallback_geometry(self.cfg.vehicle_fallback)
            c_cls, c_params = CONTROLLERS[self.cfg.controller.type]
            self.controller = c_cls(build_params(c_params, self.cfg.controller.params, "controller"), self._geom)
        if self._geom_source == "unset":
            geom, raw = vehicle_geometry(hero)
            if self._n == 0:
                self._geom_raw_first = raw
            if geom is not None:
                self._geom, self._geom_source = geom, f"carla@tick{self._n}"
                self.controller.geom = geom
            elif self._n + 1 >= GEOMETRY_RETRY_TICKS:
                self._geom_source = "fallback"
                print(f"[ModularAgent] implausible geometry for {GEOMETRY_RETRY_TICKS} ticks; using fallback. "
                      f"first={self._geom_raw_first} last={raw}", flush=True)

        ego = self._ego_state(hero, input_data, timestamp)

        t1 = time.perf_counter()
        traj = self.planner.plan(None, ego, self.route)
        t2 = time.perf_counter()
        ctrl: Control = self.controller.step(traj, ego)
        t3 = time.perf_counter()

        cte = float(traj.info.get("cte", float("nan")))
        self._abs_cte.append(abs(cte))
        lat = {"planner": (t2 - t1) * 1e3, "controller": (t3 - t2) * 1e3, "total": (t3 - t0) * 1e3}
        for k, v in lat.items():
            self._lat[k].append(v)
        if self.ticks is not None:
            dbg = self.controller.debug
            self.ticks.log({
                "frame": ego.frame, "t": ego.t, "x": ego.x, "y": ego.y, "yaw": ego.yaw, "speed": ego.speed,
                "speed_limit": ego.speed_limit if ego.speed_limit is not None else float("nan"),
                "route_s": float(traj.info["route_s"]), "route_len": float(traj.info["route_len"]),
                "cte": cte, "v_target": dbg["v_target"], "lookahead": dbg["lookahead"], "delta": dbg["delta"],
                "steer": ctrl.steer, "throttle": ctrl.throttle, "brake": ctrl.brake, "traj_id": traj.id,
                "lat_planner_ms": lat["planner"], "lat_controller_ms": lat["controller"],
                "lat_total_ms": lat["total"],
            })
        self._n += 1
        return carla.VehicleControl(steer=ctrl.steer, throttle=ctrl.throttle, brake=ctrl.brake)

    def destroy(self):
        if getattr(self, "ticks", None) is not None:
            self.ticks.close()
        if getattr(self, "_n", 0) == 0:
            return

        def pct(a: list[float], q: float) -> float:
            return float(np.percentile(a, q)) if a else float("nan")

        g = getattr(self, "_geom", None)
        write_summary(self.log_dir / f"{self.save_name}_summary.json", {
            "config": self.cfg.name, "ticks": self._n, "route_length_m": self.route.length,
            "mean_abs_cte_m": float(np.mean(self._abs_cte)), "p95_abs_cte_m": pct(self._abs_cte, 95),
            "latency_ms": {k: {"p50": pct(v, 50), "p95": pct(v, 95), "max": max(v)} for k, v in self._lat.items()},
            "vehicle_geometry": {"source": self._geom_source, **(g.__dict__ if g else {}),
                                 "raw_first_tick": getattr(self, "_geom_raw_first", None)},
        })

    # ---- helpers -------------------------------------------------------------------------

    def _ego_state(self, hero: carla.Vehicle, input_data, timestamp: float) -> EgoState:
        """Ground-truth pose (D-008) + speedometer speed (signed, forward)."""
        tf = hero.get_transform()
        speed = float(input_data["SPEED"][1]["speed"]) if "SPEED" in input_data else 0.0
        limit_kmh = hero.get_speed_limit()
        return EgoState(x=tf.location.x, y=tf.location.y, yaw=math.radians(tf.rotation.yaw), speed=speed,
                        t=float(timestamp), frame=int(CarlaDataProvider.get_world().get_snapshot().frame),
                        speed_limit=(limit_kmh / 3.6) if limit_kmh and limit_kmh > 0 else None)
