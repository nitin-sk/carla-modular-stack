"""Bench2Drive leaderboard entry point for the modular stack.

Lifecycle (docs/concepts/closed_loop_eval.md), per route, on a NEW instance each time:
    __init__ → set_global_plan (before setup!) → setup("<yaml>+<save_name>") → sensors() (1st route only)
    → run_step(input_data, t) every 50 ms → destroy()

Per tick: EgoState → [BEV provider] → Planner → [SafetyLayer] → Controller → carla.VehicleControl.
Which implementation fills each slot comes from the YAML config (configs/b0.yaml …).

Run via eval/run_b2d.sh, which puts Bench2Drive and this repo on PYTHONPATH.
"""

from __future__ import annotations

import json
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

from bev.oracle import OracleBEV, OracleBEVConfig
from bev.viz import VideoWriter
from bev.viz import render as render_bev
from control.mpc import MPCConfig, MPCController
from control.pp_pid import PPPIDConfig, PurePursuitPID, VehicleGeometry
from core.config import AgentConfig, build_params, load_config, parse_agent_config_arg
from core.logging import TickLogger, write_summary
from core.types import BEV, Control, EgoState, Route, SensorFrame
from perception.collect_data import CollectConfig, Collector, sensor_specs
from planning.lattice import LatticeConfig, LatticePlanner
from planning.route import build_route
from planning.route_follow import RouteFollowConfig, RouteFollower
from planning.safety import SafetyConfig, TTCSafetyLayer, in_lane_lead

DT = 0.05  # the leaderboard runs at 20 Hz

BEV_PROVIDERS = {"oracle": (OracleBEV, OracleBEVConfig)}  # "learned" is imported on demand (torch; B4, D-053)
LEARNED = ("learned", "learned_trt")  # B4 (torch) and B5 (TensorRT, D-056): same provider code, same logging
PLANNERS = {"route_follow": (RouteFollower, RouteFollowConfig), "lattice": (LatticePlanner, LatticeConfig)}
TERMS = ("lat_jerk", "lon_jerk", "offset", "speed", "proximity", "consistency", "lane_change", "oncoming",
         "progress")
SAFETY = {"ttc": (TTCSafetyLayer, SafetyConfig)}  # "none" = no layer (B0–B2)
CONTROLLERS = {"pp_pid": (PurePursuitPID, PPPIDConfig), "mpc": (MPCController, MPCConfig)}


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

        self.safety = None
        if self.cfg.safety.type != "none":
            s_cls, s_params = SAFETY[self.cfg.safety.type]
            self.safety = s_cls(build_params(s_params, self.cfg.safety.params, "safety"))

        p_cls, p_params = PLANNERS[self.cfg.planner.type]
        self.planner = p_cls(build_params(p_params, self.cfg.planner.params, "planner"))
        self.controller = None  # built on the first tick, once vehicle geometry is readable

        self.route: Route = build_route(self._dense_xy, step=1.0)

        out = Path(os.environ.get("B2D_RESULTS_DIR", "agent_logs"))
        self.log_dir = out / "ticks"
        self.bev = None
        self.video = None
        if self.cfg.bev.type != "none":
            if self.cfg.bev.type == "learned" and "learned" not in BEV_PROVIDERS:
                from bev.learned import LearnedBEV, LearnedBEVConfig
                BEV_PROVIDERS["learned"] = (LearnedBEV, LearnedBEVConfig)
            if self.cfg.bev.type == "learned_trt" and "learned_trt" not in BEV_PROVIDERS:  # B5 (D-056)
                from bev.learned_trt import LearnedTRTBEV, LearnedTRTBEVConfig
                BEV_PROVIDERS["learned_trt"] = (LearnedTRTBEV, LearnedTRTBEVConfig)
            b_cls, b_params = BEV_PROVIDERS[self.cfg.bev.type]
            bev_cfg = build_params(b_params, self.cfg.bev.params, "bev")
            self.bev = b_cls(bev_cfg)
            self.bev.set_route(self.route)
            # B4 logging only (D-053): the oracle BEV on the same tick, computed after the control is decided
            self._oracle = None
            if self.cfg.bev.type in LEARNED and getattr(bev_cfg, "log_oracle", False):
                self._oracle = OracleBEV(OracleBEVConfig(lane_prediction=False))
                self._oracle.set_route(self.route)
            if getattr(bev_cfg, "video", False):
                self.video = VideoWriter(self.log_dir / f"{self.save_name}_bev.mp4")
        self.ticks = TickLogger(self.log_dir / f"{self.save_name}.csv") if self.cfg.log_every_tick else None
        self._collect_cfg = build_params(CollectConfig, self.cfg.collect, "collect") if self.cfg.collect else None
        self.collector = Collector(self._collect_cfg, out, self.save_name) if self._collect_cfg else None
        self._n = 0
        self._abs_cte: list[float] = []
        self._lat: dict[str, list[float]] = {"bev": [], "planner": [], "controller": [], "total": []}
        self._geom_source = "unset"
        self._cand_log: dict[str, list] = {k: [] for k in ("tick", "id", "kind", "d_target", "feasible", "reason", "cost", *TERMS)}
        self._kinds: dict[str, int] = {}
        self._overruns = 0

    def sensors(self):
        # B0-B3 need only speed. Every camera costs rendering time (DummyAgent's suite ran at 1.1x real time).
        # Data collection (D-051) adds one LiDAR and the narrow front camera.
        specs = sensor_specs(self._collect_cfg)
        if hasattr(self.bev, "sensor_specs"):  # the learned BEV declares its rig (LiDAR + narrow camera, D-051)
            have = {s["id"] for s in specs}
            specs += [s for s in self.bev.sensor_specs() if s["id"] not in have]
        return specs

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

        tb = time.perf_counter()
        bev: BEV | None = self.bev.get(SensorFrame(input_data, ego.frame, ego.t), ego) if self.bev is not None else None
        t1 = time.perf_counter()
        traj = self.planner.plan(bev, ego, self.route)
        t2 = time.perf_counter()
        if self.safety is not None:  # D-048: may only slow the car down along the planner's path
            traj = self.safety.check(traj, bev, list(bev.objects) if bev is not None else [], ego)
        t2s = time.perf_counter()
        ctrl: Control = self.controller.step(traj, ego)
        t3 = time.perf_counter()

        cte = float(traj.info.get("cte", float("nan")))
        self._abs_cte.append(abs(cte))
        lat = {"bev": (t1 - tb) * 1e3, "planner": (t2 - t1) * 1e3, "controller": (t3 - t2s) * 1e3,
               "total": (t3 - t0) * 1e3}
        if self.safety is not None:
            lat["safety"] = (t2s - t2) * 1e3
        if self.video is not None and bev is not None:
            cands = [(c["kind"], c["xy"]) for c in traj.info.get("candidates", [])] + [("chosen", traj.xy)]
            self.video.write(render_bev(bev.grid, bev.channels, self.bev.spec, trajectories=cands,
                                        ego_pose=(ego.x, ego.y, ego.yaw),
                                        text=f"t {ego.t:6.1f} s  v {ego.speed:4.1f} m/s  bev {lat['bev']:4.1f} ms"))
        if self.collector is not None:  # reads only; after the control is decided (D-051)
            self.collector.step(self._n, input_data, ego, bev, self.route)
        learned_row = self._learned_row(bev, ego, traj) if getattr(self, "_oracle", None) is not None else {}
        for k, v in lat.items():
            self._lat.setdefault(k, []).append(v)
        self._log_candidates()
        # fixed real-time budget (D-031): pad this tick to cfg.tick_budget_ms of wall time
        compute_ms = (time.perf_counter() - t0) * 1e3
        overrun = 0
        if self.cfg.tick_budget_ms > 0:
            if compute_ms < self.cfg.tick_budget_ms:
                time.sleep((self.cfg.tick_budget_ms - compute_ms) / 1e3)
            else:
                overrun = 1
                self._overruns += 1
        tick_wall_ms = (time.perf_counter() - t0) * 1e3
        if self.ticks is not None:
            dbg = self.controller.debug
            self.ticks.log({
                "frame": ego.frame, "t": ego.t, "x": ego.x, "y": ego.y, "yaw": ego.yaw, "speed": ego.speed,
                "speed_limit": ego.speed_limit if ego.speed_limit is not None else float("nan"),
                "route_s": float(traj.info["route_s"]), "route_len": float(traj.info["route_len"]),
                "cte": cte, "v_target": dbg["v_target"], "lookahead": dbg["lookahead"], "delta": dbg["delta"],
                "steer": ctrl.steer, "throttle": ctrl.throttle, "brake": ctrl.brake, "traj_id": traj.id,
                "lat_bev_ms": lat["bev"], "lat_planner_ms": lat["planner"], "lat_controller_ms": lat["controller"],
                "lat_total_ms": lat["total"], "compute_ms": compute_ms, "tick_wall_ms": tick_wall_ms,
                "budget_overrun": overrun,
                "n_candidates": traj.info.get("n_candidates", 1), "n_feasible": traj.info.get("n_feasible", 1),
                # n_feasible counts VERIFIED candidates only; with lazy collision checks (D-033) it is a lower bound
                "n_unchecked": traj.info.get("n_unchecked", 0),
                # controller cross-track error to the PLANNED path (rear axle), for margin sizing (D-028 update)
                "track_err": float(self.controller.debug.get("cte_rear", float("nan"))),
                # centre distance to the nearest static prop / other road user: selects "near obstacle" ticks for the
                # track_err check (does the static margin cover tracking error where it matters?)
                "near_static_m": self._nearest(bev, ego, ("static",)),
                "near_actor_m": self._nearest(bev, ego, ("vehicle", "pedestrian", "cyclist")),
                "chosen_kind": traj.info.get("chosen_kind", "route"), "chosen_d": traj.info.get("chosen_d", 0.0),
                "chosen_cost": traj.info.get("chosen_cost", 0.0), "fallback": int(traj.info.get("fallback", False)),
                "rejects": json.dumps(traj.info.get("reject_counts", {}), separators=(",", ":")),
                "stops": json.dumps(traj.info.get("stops", []), separators=(",", ":")),
                "blockers": json.dumps(traj.info.get("blockers", []), separators=(",", ":")),
                **(self._safety_row(lat) if self.safety is not None else {}),
                # logging only (D-048 update): in-lane lead bumper gap and speed, NaN if none
                **dict(zip(("lead_gap_m", "lead_speed"),
                           in_lane_lead(traj.info, list(bev.objects) if bev is not None else []))),
                **learned_row,
            })
        self._n += 1
        return carla.VehicleControl(steer=ctrl.steer, throttle=ctrl.throttle, brake=ctrl.brake)

    def _safety_row(self, lat: dict) -> dict:
        """Every override with its reason (Phase 3 task 2); empty reason = no override this tick."""
        d = self.safety.debug

        def f(x):
            return float("inf") if x is None else float(x)

        return {"safety_active": int(d["safety_active"]), "safety_profile": d["safety_profile"],
                "safety_reason": d["safety_reason"], "safety_obj": "" if d["safety_obj"] is None else d["safety_obj"],
                "ttc_planned": f(d["ttc_planned"]), "ttc_chosen": f(d["ttc_chosen"]), "lat_safety_ms": lat["safety"],
                # logging only (D-048 update (a, ii)): the layer's own speed-slope estimate for the in-lane lead
                # [m/s²] (from get_velocity, not recorder positions); NaN if no lead or not enough history yet
                "lead_accel": float(d.get("lead_accel", float("nan")))}

    def _learned_row(self, bev: BEV, ego: EgoState, traj) -> dict:
        """B4 logging only (D-053), after the control is decided: the learned provider's debug, the oracle BEV of
        the same tick against it (tests/test_oracle_logging.py), the oracle's in-lane lead and the true light state."""
        from bev.compare import compare_to_oracle

        t0 = time.perf_counter()
        ob = self._oracle.get(SensorFrame({}, ego.frame, ego.t), ego)
        dbg = dict(self.bev.debug)
        lid = dbg.get("light_id", -1)
        true = "none"
        if lid is not None and lid >= 0:
            a = CarlaDataProvider.get_world().get_actor(int(lid))
            true = str(a.get_state()).split(".")[-1].lower() if a is not None else "none"
        row = {**dbg, "light_true": true,
               **compare_to_oracle(bev, ob, self.safety.debug["safety_obj"] if self.safety is not None else None),
               **dict(zip(("oracle_lead_gap_m", "oracle_lead_speed"), in_lane_lead(traj.info, list(ob.objects))))}
        row["lat_oracle_log_ms"] = (time.perf_counter() - t0) * 1e3
        dump = getattr(self.bev.cfg, "dump_dir", "")
        if dump and self._n % self.bev.cfg.dump_every == 0:  # diagnostics only (scratch)
            def objs(b):
                return np.array([(o.id, o.x, o.y, o.vx, o.vy, o.length, o.width, o.yaw, ["vehicle", "pedestrian",
                                  "cyclist", "static"].index(o.kind)) for o in b.objects], float).reshape(-1, 9)
            d = Path(dump)
            d.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(d / f"{self.save_name.split('_rep')[0]}_{self._n:05d}.npz", learned=bev.grid,
                                oracle=ob.grid, prob=getattr(self.bev, "last_prob", np.zeros(0)),
                                learned_objs=objs(bev), oracle_objs=objs(ob), pose=np.array([ego.x, ego.y, ego.yaw,
                                ego.speed, ego.t]), info=json.dumps({k: traj.info.get(k) for k in
                                                                     ("stops", "blockers", "chosen_kind")}, default=str))
        return row

    @staticmethod
    def _nearest(bev: BEV | None, ego: EgoState, kinds: tuple[str, ...]) -> float:
        """Centre-to-centre distance [m] from the ego to the nearest BEV object of these kinds (NaN if none)."""
        objs = [o for o in (bev.objects or []) if o.kind in kinds] if bev is not None else []
        return min((math.hypot(o.x - ego.x, o.y - ego.y) for o in objs), default=float("nan"))

    def destroy(self):
        if getattr(self, "ticks", None) is not None:
            self.ticks.close()
        if getattr(self, "video", None) is not None:
            self.video.close()
        if getattr(self, "_n", 0) == 0:
            return

        def pct(a: list[float], q: float) -> float:
            return float(np.percentile(a, q)) if a else float("nan")

        if self._cand_log["tick"]:
            np.savez_compressed(
                self.log_dir / f"{self.save_name}_candidates.npz",
                kinds=np.array(sorted(self._kinds, key=self._kinds.get)),
                **{k: np.asarray(v, dtype=np.int32 if k in ("tick", "id", "kind") else
                                 np.uint8 if k == "feasible" else np.float16) for k, v in self._cand_log.items()
                   if k != "reason"},
                reason=np.array(self._cand_log["reason"]))
        g = getattr(self, "_geom", None)
        write_summary(self.log_dir / f"{self.save_name}_summary.json", {
            "config": self.cfg.name, "ticks": self._n, "route_length_m": self.route.length,
            "tick_budget_ms": self.cfg.tick_budget_ms, "budget_overruns": self._overruns,
            "mean_abs_cte_m": float(np.mean(self._abs_cte)), "p95_abs_cte_m": pct(self._abs_cte, 95),
            "latency_ms": {k: {"p50": pct(v, 50), "p95": pct(v, 95), "max": max(v)} for k, v in self._lat.items()},
            "vehicle_geometry": {"source": self._geom_source, **(g.__dict__ if g else {}),
                                 "raw_first_tick": getattr(self, "_geom_raw_first", None)},
            **({"torch_peak_vram_mib": round(__import__("torch").cuda.max_memory_allocated() / 2**20)}
               if self.cfg.bev.type in LEARNED else {}),
            **({"trt_device_mib": self.bev.trt_device_mib} if hasattr(self.bev, "trt_device_mib") else {}),
            **({"collect": {"frames": self.collector.n_saved, "bytes": self.collector.bytes_saved,
                            "save_ms_p50": pct(self.collector.save_ms, 50),
                            "save_ms_p95": pct(self.collector.save_ms, 95)}} if self.collector else {}),
        })

    # ---- helpers -------------------------------------------------------------------------

    def _log_candidates(self) -> None:
        """Every candidate's cost terms on every tick (Phase 2 logging), compact: written once per route."""
        cands = getattr(self.planner, "last", None)
        if not cands:
            return
        L = self._cand_log
        for k in cands:
            L["tick"].append(self._n)
            L["id"].append(k.id)
            L["kind"].append(self._kinds.setdefault(k.kind, len(self._kinds)))
            L["d_target"].append(k.d_target)
            L["feasible"].append(2 if k.reason == "unchecked" else int(k.feasible))  # 2 = collision not checked
            L["reason"].append(k.reason)
            L["cost"].append(k.cost if k.feasible else np.inf)
            for name in TERMS:
                L[name].append(k.terms.get(name, np.nan))

    def _ego_state(self, hero: carla.Vehicle, input_data, timestamp: float) -> EgoState:
        """Ground-truth pose (D-008) + speedometer speed (signed, forward)."""
        tf = hero.get_transform()
        speed = float(input_data["SPEED"][1]["speed"]) if "SPEED" in input_data else 0.0
        limit_kmh = hero.get_speed_limit()
        return EgoState(x=tf.location.x, y=tf.location.y, yaw=math.radians(tf.rotation.yaw), speed=speed,
                        t=float(timestamp), frame=int(CarlaDataProvider.get_world().get_snapshot().frame),
                        speed_limit=(limit_kmh / 3.6) if limit_kmh and limit_kmh > 0 else None)
