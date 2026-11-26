"""Frenet lattice planner (B1+). See docs/concepts/frenet_lattice.md and planning/costs.py.

Every tick (replanning at 20 Hz is the same "receding horizon" idea MPC uses):
  1. Frenet start state (s, ṡ, d, ḋ) of the ego on the route (planning/frenet.py).
  2. Candidates = lateral profiles × longitudinal profiles, all sampled every `dt` over `horizon` seconds:
       lateral   quintic d(t): d0 → d_target in T_lat, then hold          (lane keep, nudges, lane changes)
       longitud. quartic s(t) to a target SPEED (velocity keeping, incl. following a lead at its speed),
                 quintic s(t) to a STOP POINT (red light, unserved stop sign, route end, blocking obstacle),
                 an emergency-brake profile.
  3. Feasibility (hard): acceleration/deceleration, curvature, lateral acceleration, footprint on drivable cells,
     not crossing a red-light / unserved stop-sign line we can still stop for, no collision with objects
     predicted at constant velocity (time-indexed circle checks).
  4. Cost (soft, planning/costs.py): jerk, lateral offset, speed error vs the B0 speed profile, proximity,
     consistency with the previous plan. Cheapest feasible candidate wins; if none is feasible, the emergency
     brake in the current lane is used and flagged.
  5. Output for the (unchanged) controller: geometry sampled by distance, speed shifted `preview_s` ahead in time
     (the controller tracks the speed stored at the rear-axle projection, so an unshifted plan would just
     ask for the current speed forever), 2 m of path behind the ego, and a straight tail at the end.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from core.types import BEV, EgoState, Route, Track, Trajectory
from planning.costs import CostWeights
from planning.frenet import FrenetState, ReferenceLine
from planning.quintic import Poly, quartic_coefficients, quintic_coefficients
from planning.route import build_route, lane_change_shift, smooth_lane_changes
from planning.route_follow import speed_profile


@dataclass
class LatticeConfig:
    dt: float = 0.1  # [s] sampling of candidates
    horizon: float = 5.0  # [s]
    lat_offsets: tuple[float, ...] = (-3.5, -0.5, 0.0, 0.5, 3.5)  # [m] d targets (+ = right)
    lat_durations: tuple[float, ...] = (2.0, 3.5)  # [s]
    speed_fractions: tuple[float, ...] = (1.0, 0.7, 0.4)  # of the reference speed
    lon_durations: tuple[float, ...] = (2.0, 4.0)  # [s]
    stop_durations: tuple[float, ...] = (2.0, 3.0, 4.0, 5.0)  # [s]
    # (A) durations derived from the limits: the shortest feasible T × these factors are added (smoke test: fixed
    #     T ≤ 5 s made every move from standstill violate the 3 m/s² limit, so the car never left the line)
    duration_factors: tuple[float, ...] = (1.0, 1.5)
    max_duration: float = 20.0  # [s]
    # (B) below this speed, lateral motion is planned against distance d(s), not time d(t): at walking pace a time-
    #     based sideways move becomes a near-infinite curvature (all lateral candidates were rejected at standstill)
    low_speed: float = 3.0  # [m/s]
    lat_lengths: tuple[float, ...] = (6.0, 12.0, 20.0)  # [m] for d(s)
    # speed reference = B0's speed profile (planning/route_follow.speed_profile)
    v_max: float = 8.33
    v_hard_max: float = 20.0
    use_speed_limit: bool = True
    a_lat_max: float = 2.0
    a_dec: float = 2.5
    # feasibility
    a_accel_max: float = 3.0  # [m/s²]
    a_decel_max: float = 6.0  # [m/s²] normal candidates
    a_emergency: float = 8.0  # [m/s²] emergency profile
    kappa_max: float = 0.25  # [1/m] (≈ 4 m radius)
    a_lat_hard: float = 4.0  # [m/s²]
    # geometry (ego: Lincoln MKZ ≈ 4.9 × 2.1 m)
    ego_half_length: float = 2.45
    ego_half_width: float = 1.05
    margin_vehicle: float = 0.4  # [m] added clearance to vehicles/props
    margin_pedestrian: float = 1.0  # [m] added clearance to pedestrians/cyclists
    # [m] static props only (`static.prop.*`: cones, warning signs, barriers; crashed/parked cars are vehicles): exact,
    # non-moving positions, so no prediction uncertainty. With the vehicle margin a cone line on the lane boundary
    # blocked the adjacent lane's centre (B1 smoke, 18868). Sized to cover controller tracking error: margin + circle
    # inflation (ego 0.17 m, cone 0.01 m) = 0.38 m ≥ B0's |CTE| p95 0.36 m (b0_dev_v2; p99 0.83 m not covered)
    margin_static: float = 0.2
    # temporal buffer: the ego at time t must also clear where each object will be within ±buffer seconds, so the
    # planner can't "squeeze past" just before an object arrives (it accelerated to 12 m/s in front of a crossing
    # pedestrian without this, tests/test_lattice.py) nor arrive just after it has gone
    time_buffer_pedestrian: float = 1.5  # [s]
    time_buffer_vehicle: float = 0.5  # [s]
    stop_gap: float = 1.0  # [m] stop the FRONT bumper this far before a stop line
    # [m] bumper-to-bumper gap when stopping behind a STATIONARY obstacle: from standstill the car needs ≥ 6 m to pull
    # out around it within the curvature limit (measured in tests/test_lattice.py; 4 m left it boxed in)
    follow_gap: float = 7.0
    lane_half_width: float = 1.75  # [m] corridor for "in my lane" tests
    oncoming_allowed_fraction: float = 0.05  # share of path in oncoming lanes tolerated without a stopped obstacle
    # Collision checks lazily in cost order with an exact bound (proximity only ADDS cost): once the next cheapest
    # candidate's cost without proximity is ≥ the best checked total, nothing left can win. Same choice as checking
    # everything (tests/test_lattice.py compares both); unchecked candidates are logged as such.
    lazy_collision: bool = True
    # D-036: spread GlobalRoutePlanner's one-step lane changes in the route over a speed-dependent distance
    # (planning/route.smooth_lane_changes), sized for this lateral acceleration at the first tick's speed reference
    smooth_lane_changes: bool = True
    a_lat_lane_change: float = 1.0  # [m/s²]
    lane_change_min_len: float = 10.0  # [m]
    stop_sign_served_speed: float = 0.3  # [m/s] a stop counts once we're this slow …
    stop_sign_served_dist: float = 4.0  # [m] … within this distance of the line
    # output
    preview_s: float = 0.5
    behind_m: float = 2.0
    tail_m: float = 30.0
    search_window: int = 60
    weights: CostWeights = field(default_factory=CostWeights)

    def __post_init__(self):
        if isinstance(self.weights, dict):  # from YAML; unknown keys raise TypeError (caught by build_params)
            self.weights = CostWeights(**self.weights)
        for name in ("lat_offsets", "lat_durations", "speed_fractions", "lon_durations", "stop_durations",
                     "duration_factors", "lat_lengths"):
            setattr(self, name, tuple(getattr(self, name)))


@dataclass
class Candidate:
    id: int
    kind: str  # "keep" | "follow" | "stop:<reason>" | "emergency"
    d_target: float
    t: np.ndarray
    s: Poly | None
    d: Poly
    s_t: np.ndarray = None
    sd_t: np.ndarray = None
    sdd_t: np.ndarray = None
    d_t: np.ndarray = None
    xy: np.ndarray = None
    feasible: bool = True
    reason: str = ""
    cost: float = math.inf
    terms: dict = field(default_factory=dict)


class LatticePlanner:
    """Implements the Planner protocol. Stateful: route progress, served stop signs, previous lateral target."""

    def __init__(self, cfg: LatticeConfig):
        self.cfg = cfg
        self._ref: ReferenceLine | None = None
        self._src_route: Route | None = None  # the route as given (the reference may be a smoothed copy, D-036)
        self.lane_changes: list[dict] = []
        self._idx: int | None = None
        self._served_stop_s: list[float] = []
        self._prev_d_target = 0.0
        self._prev_plan: tuple | None = None
        self.last: list[Candidate] = []

    # ---- public ------------------------------------------------------------------------------------------------
    def plan(self, bev: BEV | None, ego: EgoState, route: Route) -> Trajectory:
        c = self.cfg
        if self._ref is None or self._src_route is not route:
            self._src_route, self._idx = route, None
            self.lane_changes = []
            if c.smooth_lane_changes and route.raw_xy is not None:
                xy, self.lane_changes = smooth_lane_changes(route.raw_xy, self._v_cap(ego), c.a_lat_lane_change,
                                                            c.lane_change_min_len)
                if self.lane_changes:
                    route = build_route(xy, step=float(np.median(np.diff(route.s))))
            self._ref = ReferenceLine(route)
        ref = self._ref
        fs, self._idx = ref.from_cartesian(ego.x, ego.y, ego.yaw, max(ego.speed, 0.0),
                                           start=max((self._idx or 0) - 2, 0),
                                           window=None if self._idx is None else c.search_window)
        # (C) start from the previous plan's ACCELERATION (speed and position stay measured): replanning from a0 = 0
        #     every tick made each new plan start flat, so acceleration never built up (car crept at ~0.3 m/s)
        a0 = 0.0
        if self._prev_plan is not None and ego.t > self._prev_plan[0]:
            tp, vp, ap = self._prev_plan[1:]
            dt_since = ego.t - self._prev_plan[0]
            if abs(float(np.interp(dt_since, tp, vp)) - max(ego.speed, 0.0)) < 1.5:
                a0 = float(np.interp(dt_since, tp, ap))
        # D-040: an emergency plan carries −a_emergency, beyond what normal candidates may use; starting from it
        # rejected every normal candidate for `accel` and re-chose emergency until ~4 m/s (b1_dev_v3, 26023 seed 2)
        a0 = min(max(a0, -c.a_decel_max), c.a_accel_max)
        # nearly stopped: a carried-over braking acceleration would make every new plan start by reversing
        # (B1 smoke 3, route 10791: all candidates rejected as "reverse" after stopping)
        a0 = max(a0, -max(ego.speed, 0.0) / 0.5)
        fs = FrenetState(fs.s, fs.s_d, a0, fs.d, fs.d_d, 0.0)
        t = np.arange(0.0, c.horizon + 1e-9, c.dt)
        v_cap = self._v_cap(ego)
        s_grid = np.arange(fs.s, min(fs.s + 150.0, ref.length) + 1e-6, 1.0)
        if len(s_grid) < 2:
            s_grid = np.array([fs.s, fs.s + 1.0])
        v_ref_grid = speed_profile(s_grid - fs.s, ref.kappa(s_grid), v_cap, c.a_lat_max, c.a_dec,
                                   stop_at_end=s_grid[-1] >= ref.length - 1e-6)
        objects = list(bev.objects) if bev is not None else []
        obj_frenet = self._objects_frenet(objects, ref)
        stops = self._stop_targets(bev, ego, fs, ref, objects, obj_frenet)
        lane_leads = self._lane_leads(fs, objects, obj_frenet)  # [(lateral offset d, speed)] nearest per lane
        leads = [v for d, v in lane_leads if abs(d - fs.d) < self.cfg.lane_half_width]  # our lane: follow targets

        cands = self._generate(fs, t, v_ref_grid, s_grid, stops, leads)
        self._cache: dict = {}
        # Progress is measured against a TRAFFIC-LIMITED reference: with a moving lead in our lane, nobody can
        # usefully go faster than it, so overtaking it earns nothing on the speed term. Without this, following a
        # 4 m/s lead under a 13.9 m/s limit cost 83 and pulling into the oncoming lane 59 (tests/test_lattice.py).
        # Stopped blockers (< 1 m/s) are obstacles, not leads, so the car still goes around them.
        self._obj_tmax = _prediction_cutoffs(objects, bev, ego, t[-1] + c.time_buffer_vehicle)
        # pass 1: everything except collisions, batched over all candidates (latency: was a Python loop)
        self._evaluate_batch(cands, fs, ref, bev, ego, stops, s_grid, v_ref_grid, lane_leads)
        best = None
        for k in sorted((k for k in cands if k.feasible), key=lambda k: k.cost):  # pass 2: collisions, cheapest first
            if c.lazy_collision and best is not None and k.cost >= best.cost:
                k.reason = "unchecked"  # cannot beat `best` whatever its collision status (bound is exact)
                continue
            if objects:
                hit, prox = _collision(k, objects, c, ego, fs, self._obj_tmax, self.lane_changes)
                if hit:
                    self._reject(k, "collision")
                    continue
                k.terms["proximity"] = prox
                k.cost += c.weights.proximity * prox
            if best is None or k.cost < best.cost:
                best = k
        feas = [k for k in cands if k.feasible and k.reason != "unchecked"]
        if best is not None:
            fallback = False
        else:
            best = next(k for k in cands if k.kind == "emergency" and abs(k.d_target - fs.d) < 1e-6)
            fallback = True
        self._prev_d_target = best.d_target
        self._prev_plan = (ego.t, best.t, best.sd_t, best.sdd_t)
        self._update_served(ego, fs, stops)
        self.last = cands
        traj = self._to_trajectory(best, fs, ref)
        traj.info.update({
            "route_s": fs.s, "route_len": ref.length, "cte": fs.d, "v_cap": v_cap, "fallback": fallback,
            "n_candidates": len(cands), "n_feasible": len(feas), "chosen_kind": best.kind,
            "chosen_d": best.d_target, "chosen_cost": best.cost, "chosen_terms": best.terms,
            "stops": [(r, round(s - fs.s, 1)) for r, s in stops],
            "reject_counts": _count(k.reason for k in cands if not k.feasible),
            "n_unchecked": sum(k.reason == "unchecked" for k in cands),
            # which objects block candidates (id, kind, distance m, speed m/s, conflict time s): most frequent first
            "blockers": [list(b) + [n] for b, n in sorted(_count(getattr(k, "blocker", None) for k in cands
                                                                  if k.reason == "collision").items(),
                                                           key=lambda x: -x[1])[:3]],
            "candidates": [{"kind": "feasible" if k.feasible else "rejected", "xy": k.xy} for k in cands
                           if k is not best and k.xy is not None][:60],
            # physical lateral offsets from the original route lanes (D-036 update) for the safety layer's
            # "follower in our lane" rule (D-048): ego, and per object id (s relative to the ego, offset)
            "lane_ref": self._lane_ref(fs, objects, obj_frenet),
        })
        return traj

    # ---- inputs ------------------------------------------------------------------------------------------------
    def _v_cap(self, ego: EgoState) -> float:
        c = self.cfg
        v = c.v_max
        if c.use_speed_limit and ego.speed_limit is not None and ego.speed_limit > 0:
            v = ego.speed_limit
        return min(v, c.v_hard_max)

    def _lane_ref(self, fs: FrenetState, objects: list[Track], obj_frenet) -> dict:
        def phys(s: float, d: float) -> float:
            return (float(lane_change_shift(self.lane_changes, s)) if self.lane_changes else 0.0) + d

        return {"ego_d": phys(fs.s, fs.d),
                "objects": {o.id: (fo.s - fs.s, phys(fo.s, fo.d)) for o, fo in zip(objects, obj_frenet)
                            if fo is not None}}

    def _objects_frenet(self, objects: list[Track], ref: ReferenceLine) -> list[FrenetState | None]:
        out = []
        lo = max((self._idx or 0) - 20, 0)
        for o in objects:
            fs_o, _ = ref.from_cartesian(o.x, o.y, o.yaw, math.hypot(o.vx, o.vy), start=lo, window=200)
            out.append(fs_o if abs(fs_o.d) < 15.0 else None)
        return out

    def _route_channel_hits(self, bev: BEV, ego: EgoState, ref: ReferenceLine, s0: float, channel: str,
                            reach: float) -> list[float]:
        """Arc lengths s along the route (centre line) where `channel` is set, ahead of s0 within `reach`."""
        if bev is None or channel not in bev.channels:
            return []
        from bev.rasterize import GridSpec, world_to_grid  # local import: planner works without bev module
        spec = GridSpec(res=bev.resolution, height=bev.grid.shape[1], width=bev.grid.shape[2])
        ss = np.arange(s0, min(s0 + reach, ref.length), 0.5)
        if len(ss) == 0:
            return []
        rc = world_to_grid(ref.to_cartesian(ss, np.zeros_like(ss)), ego.x, ego.y, ego.yaw, spec)
        r, cidx = np.floor(rc[:, 0]).astype(int), np.floor(rc[:, 1]).astype(int)
        ok = (r >= 0) & (r < spec.height) & (cidx >= 0) & (cidx < spec.width)
        ch = bev.grid[bev.channels.index(channel)]
        hit = np.zeros(len(ss), bool)
        hit[ok] = ch[r[ok], cidx[ok]] > 0.5
        # first cell of each contiguous run = the near edge of a line. A sample only "hits" once it is inside a
        # set cell, which can be up to one cell past the line's true edge: move back one cell (conservative;
        # measured in tests/test_lattice.py: otherwise the car stopped 0.5 m late)
        starts = np.nonzero(hit & ~np.r_[False, hit[:-1]])[0]
        return [float(ss[i]) - bev.resolution for i in starts]

    def _stop_targets(self, bev, ego, fs, ref, objects, obj_frenet) -> list[tuple[str, float]]:
        """(reason, s of the FRONT-bumper stop point) for: red light, unserved stop sign, route end, blocker."""
        c = self.cfg
        hl = c.ego_half_length
        out: list[tuple[str, float]] = []
        for s_line in self._route_channel_hits(bev, ego, ref, fs.s, "tl_stop", 64.0)[:1]:
            out.append(("red_light", s_line - c.stop_gap - hl))
        for s_line in self._route_channel_hits(bev, ego, ref, fs.s, "stop_sign", 64.0):
            if not any(abs(s_line - x) < 6.0 for x in self._served_stop_s):
                out.append(("stop_sign", s_line - c.stop_gap - hl))
                break
        if ref.length - fs.s < 120.0:
            out.append(("route_end", ref.length - 1.0))
        best = None
        for o, fo in zip(objects, obj_frenet):
            if fo is None or fo.s <= fs.s or fo.s - fs.s > 80.0:
                continue
            if abs(fo.d - fs.d) < c.lane_half_width + o.width / 2 * 0.5 and fo.s_d < 1.0:  # (near-)stationary
                s_stop = fo.s - o.length / 2 - c.follow_gap - hl
                if best is None or s_stop < best:
                    best = s_stop
        if best is not None:
            out.append(("obstacle", best))
        return out

    def _lane_leads(self, fs, objects, obj_frenet) -> list[tuple[float, float]]:
        """Moving objects ahead (≤ 60 m, ≥ 1 m/s along the route), as (d, ṡ). Used per candidate: a candidate's
        speed reference is capped only by leads in ITS target lane (|d_lead − d_target| < half a lane)."""
        out = []
        for o, fo in zip(objects, obj_frenet):
            if fo is None or fo.s <= fs.s or fo.s - fs.s > 60.0 or o.kind == "static":
                continue
            if fo.s_d >= 1.0 and abs(fo.d) < 8.0:
                out.append((fo.d, fo.s_d))
        return out

    # ---- candidates --------------------------------------------------------------------------------------------
    def _generate(self, fs, t, v_ref_grid, s_grid, stops, leads) -> list[Candidate]:
        c = self.cfg
        v0 = max(fs.s_d, 0.0)
        v_goal = float(np.interp(fs.s + v0 * 2.0, s_grid, v_ref_grid))
        lons: list[tuple[str, Poly | None, float]] = []  # (kind, s-poly, T)
        for frac in c.speed_fractions:
            for T in self._speed_durations(v0, fs.s_dd, frac * v_goal):
                lons.append(("keep", Poly(quartic_coefficients(fs.s, v0, fs.s_dd, frac * v_goal, 0.0, T)), T))
        for v_lead in leads:
            v_f = min(v_lead, v_goal)
            for T in self._speed_durations(v0, fs.s_dd, v_f):
                lons.append(("follow", Poly(quartic_coefficients(fs.s, v0, fs.s_dd, v_f, 0.0, T)), T))
        for reason, s_stop in stops:
            if s_stop <= fs.s + 0.05:
                continue
            for T in self._stop_durations(fs, s_stop):
                lons.append((f"stop:{reason}", Poly(quintic_coefficients(fs.s, v0, fs.s_dd, s_stop, 0.0, 0.0, T)), T))
        lons.append(("emergency", None, 0.0))
        lats: list[tuple[float, Poly, float]] = []
        if v0 < c.low_speed:  # d(s): T_lat < 0 marks "length in metres along s"
            dprime = fs.d_d / max(fs.s_d, 0.5)  # ∂d/∂s ≈ tan Δψ
            for dt_ in c.lat_offsets:
                for Ls in c.lat_lengths:
                    lats.append((dt_, Poly(quintic_coefficients(fs.d, dprime, 0.0, dt_, 0.0, 0.0, Ls)), -Ls))
        else:
            for dt_ in c.lat_offsets:
                for T in c.lat_durations:
                    lats.append((dt_, Poly(quintic_coefficients(fs.d, fs.d_d, 0.0, dt_, 0.0, 0.0, T)), T))
        # emergency braking also in the CURRENT lateral position (the fallback)
        lats.append((fs.d, Poly(np.array([fs.d, 0.0, 0.0, 0.0, 0.0, 0.0])), 0.0))

        cands, i = [], 0
        for kind, sp, T_lon in lons:
            for d_target, dp, T_lat in lats:
                cand = Candidate(id=i, kind=kind, d_target=d_target, t=t, s=sp, d=dp)
                cand._T_lon, cand._T_lat = T_lon, T_lat  # type: ignore[attr-defined]
                cands.append(cand)
                i += 1
        return cands

    def _speed_durations(self, v0: float, a0: float, v1: float) -> list[float]:
        """Base durations plus the shortest one within the acceleration limits × factors. For a quartic from
        (v0, a0 = 0) to (v1, 0) the peak acceleration is 1.5·|Δv|/T, so T_min = 1.5·|Δv|/a_lim (+ slack for a0)."""
        c = self.cfg
        a_lim = c.a_accel_max if v1 >= v0 else c.a_decel_max
        t_min = 1.5 * abs(v1 - v0) / a_lim + abs(a0) / a_lim
        # derived durations replace the fixed list (keeps the candidate count, and so the plan time, down)
        return sorted({min(c.max_duration, max(t_min, min(c.lon_durations)) * f) for f in c.duration_factors})

    def _stop_durations(self, fs: FrenetState, s_stop: float) -> list[float]:
        """Base durations plus the shortest T (0.5 s grid) whose quintic to the stop point stays within the
        acceleration limits and never reverses, × factors."""
        c = self.cfg
        v0 = max(fs.s_d, 0.0)
        tt = np.linspace(0.0, 1.0, 41)
        t_min = None
        for T in np.arange(0.5, c.max_duration + 1e-9, 0.5):
            p = Poly(quintic_coefficients(fs.s, v0, fs.s_dd, s_stop, 0.0, 0.0, T))
            a, v = p.ddx(tt * T), p.dx(tt * T)
            if a.max() <= c.a_accel_max and a.min() >= -c.a_decel_max and v.min() >= -0.1:
                t_min = float(T)
                break
        if t_min is None:  # nothing within the limits: keep the fixed list (rejected later, but logged)
            return list(c.stop_durations)
        return sorted({min(c.max_duration, t_min * f) for f in c.duration_factors})

    def _sample(self, k: Candidate, fs: FrenetState) -> None:
        """Sample s(t), ṡ, s̈ and d(t). Profiles are shared by many candidates (≈14 longitudinal × 15 lateral), so
        each is sampled once per tick and cached (cut polynomial evaluations from ~2,100 to ~30 per plan)."""
        key_lon = ("lon", k.kind, id(k.s))
        if key_lon not in self._cache:
            self._sample_lon(k, fs)
            self._cache[key_lon] = (k.s_t, k.sd_t, k.sdd_t)
        k.s_t, k.sd_t, k.sdd_t = self._cache[key_lon]
        # distance-based lateral profiles depend on this candidate's s(t): key on the longitudinal profile too
        key_lat = ("lat", id(k.d), k.d_target) + ((id(k.s),) if k._T_lat < 0 else ())  # type: ignore[attr-defined]
        if key_lat not in self._cache:
            self._sample_lat(k, fs.s)
            self._cache[key_lat] = k.d_t
        k.d_t = self._cache[key_lat]

    def _sample_lon(self, k: Candidate, fs: FrenetState) -> None:
        c, t = self.cfg, k.t
        if k.kind == "emergency":
            v0 = max(fs.s_d, 0.0)
            t_stop = v0 / c.a_emergency
            tt = np.minimum(t, t_stop)
            k.s_t = fs.s + v0 * tt - 0.5 * c.a_emergency * tt**2
            k.sd_t = np.maximum(v0 - c.a_emergency * t, 0.0)
            k.sdd_t = np.where(t < t_stop, -c.a_emergency, 0.0)
        else:
            T = k._T_lon  # type: ignore[attr-defined]
            tt = np.minimum(t, T)
            k.s_t, k.sd_t, k.sdd_t = k.s.x(tt), k.s.dx(tt), k.s.ddx(tt)
            after = t > T
            if k.kind.startswith("stop"):
                k.sd_t = np.where(after, 0.0, k.sd_t)
            else:  # hold the end speed
                k.s_t = np.where(after, k.s.x(T) + k.s.dx(T) * (t - T), k.s_t)
                k.sd_t = np.where(after, k.s.dx(T), k.sd_t)
            k.sdd_t = np.where(after, 0.0, k.sdd_t)

    def _sample_lat(self, k: Candidate, s0: float = 0.0) -> None:
        t = k.t
        T_lat = k._T_lat  # type: ignore[attr-defined]
        if T_lat < 0:  # d(s) over |T_lat| metres from the start
            u = np.clip(k.s_t - s0, 0.0, -T_lat)
            k.d_t = np.where(k.s_t - s0 > -T_lat, k.d_target, k.d.x(u))
            return
        tl = np.minimum(t, T_lat) if T_lat > 0 else np.zeros_like(t)
        k.d_t = np.where(t > T_lat, k.d_target, k.d.x(tl)) if T_lat > 0 else np.full_like(t, k.d_target)

    # ---- evaluation ------------------------------------------------------------------------------------------
    def _evaluate_batch(self, cands, fs, ref, bev, ego, stops, s_grid, v_ref_grid, lane_leads) -> None:
        """Pass 1 for ALL candidates as (K, T) arrays: limits, curvature, drivable footprint, stop lines, oncoming rule,
        and every cost term except proximity (added in pass 2 after the collision check). Same checks and costs as
        the per-candidate version it replaced (tests/test_lattice.py::test_batched_cost_equals_reference_cost)."""
        c = self.cfg
        for k in cands:
            self._sample(k, fs)
        S = np.stack([k.s_t for k in cands])
        SD = np.stack([k.sd_t for k in cands])
        SDD = np.stack([k.sdd_t for k in cands])
        D = np.stack([k.d_t for k in cands])
        K, T = S.shape
        emergency = np.array([k.kind == "emergency" for k in cands])
        reason = np.full(K, "", dtype=object)

        def reject(mask, why):
            new = mask & (reason == "")
            reason[new] = why

        # 1. longitudinal limits
        reject((SD < -0.1).any(1), "reverse")
        reject(~emergency & ((SDD > c.a_accel_max + 1e-6) | (SDD < -c.a_decel_max - 1e-6)).any(1), "accel")
        # Cartesian, once for every sample of every candidate
        XY = ref.to_cartesian(S.ravel(), D.ravel()).reshape(K, T, 2)
        seg = np.diff(XY, axis=1)
        ds = np.hypot(seg[..., 0], seg[..., 1])
        heading = np.arctan2(seg[..., 1], seg[..., 0])
        # 2. curvature / lateral acceleration over ≥ 1 m chords (see the per-candidate note below)
        arc = np.concatenate([np.zeros((K, 1)), np.cumsum(ds, axis=1)], axis=1)
        for i in np.nonzero((reason == "") & (arc[:, -1] > 2.0))[0]:
            sa = np.arange(0.0, arc[i, -1], 1.0)
            px, py = np.interp(sa, arc[i], XY[i, :, 0]), np.interp(sa, arc[i], XY[i, :, 1])
            kap = np.abs(np.diff(np.unwrap(np.arctan2(np.diff(py), np.diff(px)))))
            if kap.size and (kap > c.kappa_max).any():
                reason[i] = "curvature"
            elif kap.size and ((np.interp(sa[1:-1], arc[i], SD[i]) ** 2 * kap) > c.a_lat_hard).any():
                reason[i] = "lat_accel"
        # 3. drivable footprint + oncoming share, one grid gather for everything
        yaw = np.concatenate([heading, heading[:, -1:]], axis=1)
        yaw = np.where(np.concatenate([ds, np.zeros((K, 1))], axis=1) > 0.05, yaw, ego.yaw)
        oncoming = np.zeros(K)
        if bev is not None and "drivable" in bev.channels:
            nrm = np.stack([-np.sin(yaw), np.cos(yaw)], axis=-1) * (c.ego_half_width * 0.8)
            pts = np.stack([XY, XY + nrm, XY - nrm], axis=2)  # (K, T, 3, 2)
            drv, inside = _gather(bev, ego, pts.reshape(-1, 2), "drivable")
            drv, inside = drv.reshape(K, T, 3), inside.reshape(K, T, 3)
            off = (inside & ~drv).sum(axis=(1, 2)) > 0.001 * np.maximum(inside.sum(axis=(1, 2)), 1)
            reject(off, "off_road")
            if "same_direction" in bev.channels:
                same, _ = _gather(bev, ego, XY.reshape(-1, 2), "same_direction")
                same = same.reshape(K, T)
                c_in, c_drv = inside[:, :, 0], drv[:, :, 0]
                oncoming = (c_in & c_drv & ~same).sum(1) / np.maximum(c_in.sum(1), 1)
        # 4. stop lines we can still stop for
        v0 = max(fs.s_d, 0.0)
        s_max = S.max(1)
        for why, s_stop in stops:
            # "can I still stop?" is measured to the LINE (s_stop + stop_gap), not to the stop point stop_gap before
            # it: after the controller crept past the stop point at ~0.3 m/s, the old test said "can't stop", dropped
            # the red light, and the car drove through on red (B1 v2, 11658, all seeds; D-038). Past the stop point
            # but still able to stop before the line: no forward motion beyond where we are.
            if why in ("red_light", "stop_sign") and s_stop + c.stop_gap - fs.s >= v0**2 / (2 * c.a_decel_max) - 0.5:
                reject(s_max > max(s_stop + 0.5, fs.s + 0.25), f"runs_{why}")
        # 6. oncoming lanes only to get around a STOPPED obstacle in our lane (D-030 update)
        if not any(r == "obstacle" for r, _ in stops):
            reject(oncoming > c.oncoming_allowed_fraction, "oncoming")
        # 7. costs (same terms as planning/costs.candidate_cost), per-target-lane speed cap
        d_target = np.array([k.d_target for k in cands])
        cap = np.full(K, np.inf)
        for d_l, v_l in lane_leads:
            cap = np.where(np.abs(d_l - d_target) < c.lane_half_width, np.minimum(cap, v_l), cap)
        v_des = np.interp(S, s_grid, v_ref_grid)
        v_ref = np.minimum(v_des, cap[:, None])
        w = c.weights
        jerk_d = np.diff(D, 3, axis=1) / c.dt**3
        jerk_s = np.diff(S, 3, axis=1) / c.dt**3
        terms = {
            "lat_jerk": np.mean(jerk_d**2, axis=1), "lon_jerk": np.mean(jerk_s**2, axis=1),
            "offset": np.mean(D**2, axis=1), "speed": np.mean((v_ref - SD) ** 2, axis=1),
            "proximity": np.zeros(K), "consistency": (d_target - self._prev_d_target) ** 2,
            "lane_change": (np.abs(d_target - fs.d) > 1.0).astype(float), "oncoming": oncoming,
            "progress": np.mean(np.maximum(v_des - cap[:, None], 0.0) ** 2, axis=1),
        }
        cost = sum(getattr(w, n) * v for n, v in terms.items())
        for i, k in enumerate(cands):
            k.xy = XY[i]
            if reason[i]:
                k.feasible, k.reason = False, reason[i]
                continue
            k.cost = float(cost[i])
            k.terms = {n: float(v[i]) for n, v in terms.items()}

    @staticmethod
    def _reject(k: Candidate, reason: str) -> None:
        k.feasible, k.reason = False, reason

    def _update_served(self, ego: EgoState, fs: FrenetState, stops) -> None:
        c = self.cfg
        for reason, s_stop in stops:
            if reason == "stop_sign" and ego.speed < c.stop_sign_served_speed and abs(s_stop - fs.s) < c.stop_sign_served_dist:
                self._served_stop_s.append(s_stop + c.stop_gap + c.ego_half_length)  # back to the line's s

    # ---- output ------------------------------------------------------------------------------------------------
    def _to_trajectory(self, k: Candidate, fs: FrenetState, ref: ReferenceLine) -> Trajectory:
        c = self.cfg
        s_end = float(np.max(k.s_t))
        ss = np.arange(fs.s - c.behind_m, max(s_end, fs.s) + c.tail_m + 1e-6, 0.5)
        # d as a function of s along the candidate (s(t) is non-decreasing); hold d0 behind, d_end beyond
        s_mono = np.maximum.accumulate(k.s_t)
        uniq, first = np.unique(s_mono, return_index=True)
        d_of_s = np.interp(ss, uniq, k.d_t[first], left=fs.d, right=k.d_t[-1])
        # speed at each geometry point: time at which the plan reaches it, + preview
        t_of_s = np.interp(ss, uniq, k.t[first], left=0.0, right=k.t[-1])
        v = np.interp(t_of_s + c.preview_s, k.t, k.sd_t)
        if k.kind.startswith("stop") or k.kind == "emergency":
            v[ss > s_end] = 0.0
        xy = ref.to_cartesian(ss, d_of_s)
        seg = np.hypot(*np.diff(xy, axis=0).T)
        s_out = np.r_[0.0, np.cumsum(seg)]
        return Trajectory(xy=xy, s=s_out, v=np.maximum(v, 0.0), id=k.id,
                          info={"t_plan": k.t, "s_plan": k.s_t, "d_plan": k.d_t, "v_plan": k.sd_t})


# ---- helpers ---------------------------------------------------------------------------------------------------
def _count(reasons) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in reasons:
        out[r] = out.get(r, 0) + 1
    return out


def _gather(bev: BEV, ego: EgoState, pts: np.ndarray, channel: str) -> tuple[np.ndarray, np.ndarray]:
    """(value > 0.5, inside the grid) for world points `pts` (N, 2)."""
    from bev.rasterize import GridSpec, world_to_grid
    spec = GridSpec(res=bev.resolution, height=bev.grid.shape[1], width=bev.grid.shape[2])
    rc = world_to_grid(pts, ego.x, ego.y, ego.yaw, spec)
    r, col = np.floor(rc[:, 0]).astype(int), np.floor(rc[:, 1]).astype(int)
    ok = (r >= 0) & (r < spec.height) & (col >= 0) & (col < spec.width)
    val = np.zeros(len(pts), bool)
    val[ok] = bev.grid[bev.channels.index(channel)][r[ok], col[ok]] > 0.5
    return val, ok


# Bodies as N circles along their length, centres at ±(2i+1)/N of the half-length, radius √((L/2N)² + (W/2)²).
# 3 circles over-stated the half-width by ≈0.27 m per car (B1 smoke 4, route 334; see D-028 update).
N_CIRCLES = 4
CIRCLE_OFFSETS = (2 * np.arange(N_CIRCLES) + 1 - N_CIRCLES) / N_CIRCLES  # (−3/4, −1/4, 1/4, 3/4)


def _predicted_poses(o: Track, tt: np.ndarray, tmax: dict[int, float] | None):
    """Object poses at times tt (any shape): along each lane-following branch (D-032) if it has any, else at constant
    velocity, held where that leaves the road (tmax)."""
    speed = math.hypot(o.vx, o.vy)
    if o.paths:
        from bev.prediction import positions_at
        for path in o.paths:
            yield positions_at(path, speed * tt)
        return
    tt_cv = np.minimum(tt, tmax[o.id]) if tmax and o.id in tmax else tt
    yield o.x + o.vx * tt_cv, o.y + o.vy * tt_cv, np.full(tt.shape, o.yaw)


def _prediction_cutoffs(objects: list[Track], bev: BEV | None, ego: EgoState, t_max: float) -> dict[int, float]:
    """Constant-velocity prediction, truncated where it leaves the road: for each vehicle, the first time its
    extrapolated centre lands on a NON-drivable cell inside the grid; it is held there afterwards. Why: at junctions,
    cars 60 m away extrapolated in a straight line for 5 s crossed our path through buildings, so an unprotected
    left turn never found a gap (B1 smoke 3, route 334). Pedestrians/cyclists are not truncated (sidewalks)."""
    out: dict[int, float] = {}
    if bev is None or "drivable" not in bev.channels:
        return out
    from bev.rasterize import GridSpec, world_to_grid
    spec = GridSpec(res=bev.resolution, height=bev.grid.shape[1], width=bev.grid.shape[2])
    drv = bev.grid[bev.channels.index("drivable")]
    ts = np.arange(0.0, t_max + 1e-9, 0.25)
    for o in objects:
        if o.kind in ("pedestrian", "cyclist", "static") or math.hypot(o.vx, o.vy) < 0.5 or o.paths:
            continue
        rc = world_to_grid(np.stack([o.x + o.vx * ts, o.y + o.vy * ts], axis=1), ego.x, ego.y, ego.yaw, spec)
        r, col = np.floor(rc[:, 0]).astype(int), np.floor(rc[:, 1]).astype(int)
        ok = (r >= 0) & (r < spec.height) & (col >= 0) & (col < spec.width)
        off = np.zeros(len(ts), bool)
        off[ok] = drv[r[ok], col[ok]] < 0.5
        if off.any():
            out[o.id] = float(ts[int(np.argmax(off))])
    return out


def _collision(k: Candidate, objects: list[Track], c: LatticeConfig, ego: EgoState, fs: FrenetState,
               tmax: dict[int, float] | None = None, lane_changes: list[dict] | None = None) -> tuple[bool, float]:
    """Time-indexed check: ego and each object = N_CIRCLES circles along their length, objects moved at constant
    velocity (held where they leave the road). Returns (collides, proximity score). Objects BEHIND the ego are ignored
    for candidates that keep their lane (they must avoid us), but not for lateral moves (a lane change can cut
    someone off). Checked every 2nd time sample (0.2 s): the ±buffer steps (0.25 s) cover the gaps."""
    sel = slice(None, None, 2)
    t = k.t[sel]
    # ego pose along the candidate
    seg = np.diff(k.xy, axis=0)
    yaw = np.r_[np.arctan2(seg[:, 1], seg[:, 0]), 0.0]
    moving = np.r_[np.hypot(seg[:, 0], seg[:, 1]) > 0.05, False]
    yaw = np.where(moving, yaw, ego.yaw)
    yaw = _ffill(yaw, moving, ego.yaw)
    off = CIRCLE_OFFSETS * c.ego_half_length
    xy, yaw = k.xy[sel], yaw[sel]
    ex = xy[:, None, 0] + np.cos(yaw)[:, None] * off  # (T, N)
    ey = xy[:, None, 1] + np.sin(yaw)[:, None] * off
    r_e = math.hypot(c.ego_half_length / N_CIRCLES, c.ego_half_width)
    # "keeps its lane" is judged PHYSICALLY: offset from the original route lanes = D-036 reference shift + d. With a
    # route lane change in the (smoothed) reference, a d = 0 candidate crosses into the next lane, and skipping rear
    # objects then ignored a faster car closing from behind in the target lane (smoke 7: 26023, 36792 collisions;
    # tests/test_rear_filter_lane_change.py). Without lane changes this is |d(t) − d0| < 1 over the path, i.e. the
    # old |d_target − d0| < 1 for these monotone lateral profiles.
    if lane_changes:
        phys = lane_change_shift(lane_changes, k.s_t) + k.d_t
        keeps_lane = float(np.max(np.abs(phys - (float(lane_change_shift(lane_changes, fs.s)) + fs.d)))) < 1.0
    else:
        keeps_lane = abs(k.d_target - fs.d) < 1.0
    cy, sy = math.cos(ego.yaw), math.sin(ego.yaw)
    xmin, xmax = float(k.xy[:, 0].min()), float(k.xy[:, 0].max())
    ymin, ymax = float(k.xy[:, 1].min()), float(k.xy[:, 1].max())
    prox = 0.0
    for o in objects:
        rel_f = cy * (o.x - ego.x) + sy * (o.y - ego.y)
        if keeps_lane and rel_f < -c.ego_half_length:
            continue
        ped = o.kind in ("pedestrian", "cyclist")
        margin = c.margin_pedestrian if ped else (c.margin_static if o.kind == "static" else c.margin_vehicle)
        buf = c.time_buffer_pedestrian if ped else c.time_buffer_vehicle
        ooff = CIRCLE_OFFSETS * (o.length / 2)
        r_o = math.hypot(o.length / (2 * N_CIRCLES), o.width / 2)
        tt = np.maximum(t[:, None] + np.arange(-buf, buf + 1e-9, 0.25)[None, :], 0.0)  # (T, B)
        clearance = np.full(len(t), np.inf)
        for ox, oy, oyaw in _predicted_poses(o, tt, tmax):  # one (T, B) pose set per predicted branch
            # broad phase: this branch's swept box vs the candidate's box, 8 m slack
            if ox.min() - 8 > xmax or ox.max() + 8 < xmin or oy.min() - 8 > ymax or oy.max() + 8 < ymin:
                continue
            oxs = ox[..., None] + np.cos(oyaw)[..., None] * ooff  # (T, B, N)
            oys = oy[..., None] + np.sin(oyaw)[..., None] * ooff
            dist = np.hypot(ex[:, None, :, None] - oxs[:, :, None, :], ey[:, None, :, None] - oys[:, :, None, :])
            clearance = np.minimum(clearance, dist.min(axis=(1, 2, 3)) - r_e - r_o)  # any branch counts
        if np.any(clearance < margin):
            ti = int(np.argmax(clearance < margin))
            k.blocker = (o.id, o.kind, round(float(np.hypot(o.x - ego.x, o.y - ego.y)), 1),
                         round(float(np.hypot(o.vx, o.vy)), 1), round(float(t[ti]), 1))
            return True, math.inf
        prox = max(prox, float(np.max(np.exp(-np.maximum(clearance, 0.0) / (2.0 if ped else 1.0)))))
    return False, prox


def _ffill(values: np.ndarray, valid: np.ndarray, default: float) -> np.ndarray:
    out = values.copy()
    last = default
    for i in range(len(out)):
        if valid[i]:
            last = out[i]
        else:
            out[i] = last
    return out
