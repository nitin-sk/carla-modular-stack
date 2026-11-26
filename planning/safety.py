"""TTC safety layer (Phase 3, D-048): the last check between planner and controller.

Idea (docs/concepts/ttc_safety.md): keep the planner's PATH and ask, for a handful of speed profiles along it, "when
would we first touch somebody?" That time is a generalised time-to-collision. The textbook TTC (gap / closing speed
to the car ahead) only sees the lead car; this version sees anyone whose predicted motion crosses our swept path,
including crossing traffic and cars merging into our lane from behind, the case the planner's rear filter misses
(B1 v4: 36792 seeds 0 and 2).

Per tick:
  1. Profiles, gentlest first: plan, hold (no acceleration), yield (−2 m/s²), comfort (−4), emergency (−8). Each is
     min(planned speed, profile), so the layer can only ever SLOW the car, never overrule a planner stop.
  2. TTC(profile) = first time the ego's body (circles, as in the lattice) moved along the path with that profile
     comes within a margin of an object's predicted body (the planner's own predictor: lane-following branches, else
     constant velocity held where it leaves the road), over 4 s. ∞ if never.
  3. Choice: plan if its TTC is ∞ (pass-through, the normal case); else the gentlest conflict-free profile; if none,
     the one whose first conflict comes LATEST (brake for threats ahead, don't brake-check one from the side).
  4. Pedestrian-in-path rule: a pedestrian/cyclist inside our path corridor ahead, within stopping distance, and on
     a drivable cell (or inside the car's own footprint), forces at least `comfort`, whatever CV predicts.
  5. Hysteresis: an override is held until the plan has been conflict-free for 0.5 s.

Which objects (Nitin's change 1 to D-048): followers in OUR lane are ignored (they must avoid us; CV puts every faster
follower into our bumper under every profile), judged physically from the lattice's lane reference (D-036). Rear
objects in another lane are checked: they matter only if their predicted path enters our corridor.

Margins are strictly smaller than the planner's (vehicle 0.2 vs 0.4, static 0.1 vs 0.2, pedestrian 0.5 vs 1.0 m) and
there is no time buffer: the layer should fire on predicted contact, not on what the planner judged comfortable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from core.types import BEV, EgoState, Track, Trajectory
from planning.lattice import CIRCLE_OFFSETS, N_CIRCLES, _gather, _predicted_poses, _prediction_cutoffs
from planning.route import project

PROFILES = ("plan", "hold", "yield", "comfort", "emergency")
COMFORT = PROFILES.index("comfort")


@dataclass
class SafetyConfig:
    horizon: float = 4.0  # [s] stopping from 13.9 m/s at 4 m/s² takes 3.5 s
    dt: float = 0.1  # [s]
    a_yield: float = 2.0  # [m/s²]
    a_comfort: float = 4.0
    a_emergency: float = 8.0  # = the lattice's a_emergency
    margin_vehicle: float = 0.2  # [m] < planner 0.4
    margin_static: float = 0.1  # < planner 0.2
    margin_pedestrian: float = 0.5  # < planner 1.0
    ego_half_length: float = 2.45  # lattice values
    ego_half_width: float = 1.05
    lane_half_width: float = 1.75  # "in our lane" for followers (as the lattice)
    hold_ticks: int = 10  # 0.5 s at 20 Hz
    preview_s: float = 0.5  # the lattice's speed preview (D-042): output convention for pure pursuit
    range_m: float = 60.0  # objects farther than this are ignored
    ped_corridor: float = 0.8  # in-path rule: |lateral| < half width + this (1.85 m)
    ped_footprint: float = 0.3  # ... and on a drivable cell, or |lateral| < half width + this (1.35 m)
    ped_stop_buffer: float = 3.0  # [m] in-path rule range = v²/(2 a_comfort) + half length + this
    # D-048 update (a): constant-acceleration prediction for BRAKING vehicles. Acceleration = least-squares slope of
    # each id's speed over the last `accel_window_s`; used only when below `accel_threshold` (clearly braking), and
    # the prediction stops at zero speed. Everyone else keeps the planner's predictor (CV / lane-following).
    lead_accel_prediction: bool = True
    accel_window_s: float = 0.25
    # −1.0 in update (a); −3.5 in update (a, ii): the smallest threshold that passes the smoke 2 dip replay
    # (−3.4 m/s² for 0.25 s, then recovering) with the 1-D crash onsets at −8 m/s² unchanged (3.0 / 2.0 m). Cost: a
    # lead braking at −3 m/s² is predicted at constant velocity again (scripts/diag/braking_lead_1d.py).
    accel_threshold: float = -3.5  # [m/s²]
    # D-048 update (a, ii): CA only for the in-lane lead (in_lane_lead's selection). Crossing and adjacent cars stay on
    # the planner's predictor: in smoke 2 their speed dips (≈ −3.4 m/s² for 0.25 s, then recovering) were false alarms.
    accel_lead_only: bool = True
    # (i) persistence: CA needs the estimate below the threshold in this many consecutive ticks (1 = no persistence)
    accel_persist_ticks: int = 1


def choose_profile(ttcs, min_index: int = 0) -> int:
    """Gentlest conflict-free profile at or above min_index; if none, the latest first conflict (ties → gentler)."""
    idx = range(min_index, len(ttcs))
    for i in idx:
        if ttcs[i] == math.inf:
            return i
    best = max(ttcs[i] for i in idx)
    return next(i for i in idx if ttcs[i] == best)


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def in_path_pedestrian(p: Track, traj: Trajectory, ego: EgoState, bev: BEV | None, cfg: SafetyConfig,
                       s_ego: float | None = None) -> bool:
    """Pedestrian/cyclist inside our corridor ahead within stopping distance, on the road (Nitin's change 2): a
    pedestrian waiting on the sidewalk next to the kerb is not 'in our path'."""
    if p.kind not in ("pedestrian", "cyclist"):
        return False
    if s_ego is None:
        s_ego = project(traj.xy, traj.s, (ego.x, ego.y)).s
    pr = project(traj.xy, traj.s, (p.x, p.y))
    v0 = max(ego.speed, 0.0)
    reach = v0 ** 2 / (2 * cfg.a_comfort) + cfg.ego_half_length + cfg.ped_stop_buffer
    if not 0.0 < pr.s - s_ego <= reach or pr.dist >= cfg.ego_half_width + cfg.ped_corridor:
        return False
    if pr.dist < cfg.ego_half_width + cfg.ped_footprint:
        return True
    if bev is None or "drivable" not in bev.channels:
        return True  # no map: be conservative
    on_road, inside = _gather(bev, ego, np.array([[p.x, p.y]]), "drivable")
    return bool(on_road[0]) or not bool(inside[0])


def _lead_track(info: dict, objects: list[Track], ego_half_length: float = 2.45, lane_half_width: float = 1.75,
                ego: EgoState | None = None) -> tuple[Track | None, float]:
    """The nearest vehicle ahead in our lane and its bumper gap [m], judged physically with the lattice's lane
    reference (D-036). Without a lane reference: in the ego frame if `ego` is given (as `_relevant` does), else none."""
    lane = info.get("lane_ref")
    best: tuple[Track | None, float] = (None, math.inf)
    for o in objects:
        if o.kind != "vehicle":
            continue
        if lane:
            if o.id not in lane["objects"]:
                continue
            rel_s, d = lane["objects"][o.id]
            lat = d - lane["ego_d"]
        elif ego is not None:
            dx, dy = o.x - ego.x, o.y - ego.y
            cy, sy = math.cos(ego.yaw), math.sin(ego.yaw)
            rel_s, lat = cy * dx + sy * dy, -sy * dx + cy * dy
        else:
            continue
        if rel_s > 0.0 and abs(lat) < lane_half_width:
            gap = rel_s - ego_half_length - o.length / 2.0
            if gap < best[1]:
                best = (o, gap)
    return best


def in_lane_lead(info: dict, objects: list[Track], ego_half_length: float = 2.45,
                 lane_half_width: float = 1.75) -> tuple[float, float]:
    """LOGGING ONLY (D-048 update): bumper gap [m] and speed [m/s] of the nearest vehicle ahead in our lane, judged
    physically with the lattice's lane reference (D-036); (nan, nan) if there is none or no lane reference. Reads its
    inputs, never modifies them. The same selection (`_lead_track`) picks the one vehicle that gets constant-
    acceleration prediction in the safety layer (D-048 update (a, ii))."""
    o, gap = _lead_track(info, objects, ego_half_length, lane_half_width)
    return (gap, math.hypot(o.vx, o.vy)) if o is not None else (math.nan, math.nan)


class TTCSafetyLayer:
    def __init__(self, cfg: SafetyConfig):
        self.cfg = cfg
        self.t = np.arange(0.0, cfg.horizon + 1e-9, cfg.dt)
        self._held = 0  # profile index being held (0 = none)
        self._held_obj: int | None = None
        self._clear = 0
        self._vhist: dict[int, list[tuple[float, float]]] = {}  # id → [(t, speed)] for the acceleration estimate
        self._acc: dict[int, float] = {}
        self._below: dict[int, int] = {}  # id → consecutive ticks with the estimate below the threshold
        self._ca_ids: set[int] = set()  # vehicles predicted with constant acceleration this tick
        self.debug: dict = {}

    # ---- public ------------------------------------------------------------------------------------------------
    def check(self, traj: Trajectory, bev: BEV | None, tracks: list[Track], ego: EgoState) -> Trajectory:
        c = self.cfg
        self._update_accel(tracks, ego.t)
        lead, _ = _lead_track(traj.info, tracks, c.ego_half_length, c.lane_half_width, ego)
        self._select_ca(lead)
        lead_dbg = {"lead_id": None if lead is None else lead.id,
                    "lead_accel": self._acc.get(lead.id, math.nan) if lead is not None else math.nan}
        try:
            return self._check(traj, bev, tracks, ego, c)
        finally:
            self.debug.update(lead_dbg)  # logging only: the estimate the layer itself used (NaN if none)

    def _check(self, traj, bev, tracks, ego, c) -> Trajectory:
        s0 = project(traj.xy, traj.s, (ego.x, ego.y)).s
        objs = self._relevant(tracks, ego, traj)
        tmax = _prediction_cutoffs(objs, bev, ego, c.horizon) if objs else {}
        speeds = self._profiles(traj, ego)
        # in-path pedestrians (nearest first)
        peds = sorted((o for o in objs if in_path_pedestrian(o, traj, ego, bev, c, s0)),
                      key=lambda o: math.hypot(o.x - ego.x, o.y - ego.y))
        min_index = COMFORT if peds else 0

        ttc0, obj0 = self._ttc(traj, s0, speeds[:1], objs, tmax, ego)
        if ttc0[0] == math.inf and not peds:
            if self._held:
                self._clear += 1
                if self._clear < c.hold_ticks:
                    return self._override(traj, s0, speeds, self._held, "hold", self._held_obj, math.inf, None)
                self._held, self._held_obj = 0, None
            self.debug = self._dbg(False, 0, "", None, math.inf, math.inf)
            return traj

        ttcs, _ = self._ttc(traj, s0, speeds, objs, tmax, ego)
        k = choose_profile(ttcs, min_index)
        if peds:
            reason, obj = "pedestrian_in_path", peds[0].id
        else:
            obj = obj0[0]
            reason = self._reason(next(o for o in objs if o.id == obj), ego, traj)
        if k == 0:  # the plan itself has the latest conflict: nothing better to do (not an override)
            self._held, self._held_obj = 0, None
            self.debug = self._dbg(False, 0, "", obj, ttcs[0], ttcs[0])
            return traj
        self._held, self._held_obj, self._clear = k, obj, 0
        return self._override(traj, s0, speeds, k, reason, obj, ttcs[0], ttcs[k])

    # ---- internals ---------------------------------------------------------------------------------------------
    def _update_accel(self, tracks: list[Track], t: float) -> None:
        """Speed history per vehicle id → acceleration = least-squares slope over the last accel_window_s
        (≥ 3 samples spanning ≥ 0.15 s; at 20 Hz a 0.25 s window has 6 samples, which smooths simulator jitter)."""
        c = self.cfg
        self._acc = {}
        for o in tracks:
            if o.kind != "vehicle":
                continue
            h = self._vhist.setdefault(o.id, [])
            if not h or t > h[-1][0]:
                h.append((t, math.hypot(o.vx, o.vy)))
            while h and h[0][0] < t - c.accel_window_s - 1e-9:
                h.pop(0)
            if len(h) >= 3 and h[-1][0] - h[0][0] >= 0.15:
                ts, vs = np.array(h).T
                self._acc[o.id] = float(np.polyfit(ts - ts[-1], vs, 1)[0])
            a = self._acc.get(o.id)
            self._below[o.id] = self._below.get(o.id, 0) + 1 if a is not None and a < c.accel_threshold else 0
        for k in [k for k, h in self._vhist.items() if h[-1][0] < t - 1.0]:
            del self._vhist[k]
            self._below.pop(k, None)

    def _select_ca(self, lead: Track | None) -> None:
        """Which vehicles get constant-acceleration prediction this tick: clearly braking (estimate below the
        threshold for accel_persist_ticks ticks), and with accel_lead_only only the in-lane lead (update (a, ii))."""
        c = self.cfg
        cand = {i for i, n in self._below.items() if n >= c.accel_persist_ticks and i in self._acc}
        if c.accel_lead_only:
            cand &= {lead.id} if lead is not None else set()
        self._ca_ids = cand if c.lead_accel_prediction else set()

    def _poses(self, o: Track, tmax: dict[int, float]):
        """The planner's predictor, except for the vehicles in `_ca_ids` (the clearly braking in-lane lead): constant
        acceleration, held at standstill."""
        a = self._acc.get(o.id)
        if o.id not in self._ca_ids or a is None:
            yield from _predicted_poses(o, self.t, tmax)
            return
        v = math.hypot(o.vx, o.vy)
        t_stop = v / -a

        def dist(tt):
            tt = np.minimum(tt, t_stop)
            return v * tt + 0.5 * a * tt ** 2

        if o.paths:
            from bev.prediction import positions_at
            for path in o.paths:
                yield positions_at(path, dist(self.t))
            return
        tt = np.minimum(self.t, tmax[o.id]) if o.id in tmax else self.t
        d = dist(tt)
        ux, uy = (o.vx / v, o.vy / v) if v > 1e-6 else (math.cos(o.yaw), math.sin(o.yaw))
        yield o.x + ux * d, o.y + uy * d, np.full(self.t.shape, o.yaw)

    def _relevant(self, tracks: list[Track], ego: EgoState, traj: Trajectory) -> list[Track]:
        """Objects within range, minus followers in our own lane (judged physically with the lattice's lane
        reference when present, D-036; else laterally in the ego frame)."""
        c = self.cfg
        cy, sy = math.cos(ego.yaw), math.sin(ego.yaw)
        lane = traj.info.get("lane_ref")
        out = []
        for o in tracks:
            dx, dy = o.x - ego.x, o.y - ego.y
            if dx * dx + dy * dy > c.range_m ** 2:
                continue
            rel_f = cy * dx + sy * dy
            if rel_f < -c.ego_half_length:
                if lane is not None and o.id in lane["objects"]:
                    same = abs(lane["objects"][o.id][1] - lane["ego_d"]) < c.lane_half_width
                else:
                    same = abs(-sy * dx + cy * dy) < c.lane_half_width
                if same:
                    continue
            out.append(o)
        return out

    def _profiles(self, traj: Trajectory, ego: EgoState) -> np.ndarray:
        """(P, T) speeds: min(plan, profile), all from the measured speed."""
        c, t = self.cfg, self.t
        v0 = max(ego.speed, 0.0)
        if "t_plan" in traj.info and "v_plan" in traj.info:
            plan = np.interp(t, np.asarray(traj.info["t_plan"]), np.asarray(traj.info["v_plan"]))
        else:
            plan = np.full_like(t, float(np.interp(project(traj.xy, traj.s, (ego.x, ego.y)).s, traj.s, traj.v)))
        caps = [np.full_like(t, np.inf), np.full_like(t, v0)] + [np.maximum(v0 - a * t, 0.0)
                                                                 for a in (c.a_yield, c.a_comfort, c.a_emergency)]
        return np.minimum(plan[None, :], np.array(caps))

    def _dist(self, speeds: np.ndarray) -> np.ndarray:
        return np.concatenate([np.zeros((len(speeds), 1)),
                               np.cumsum(0.5 * (speeds[:, 1:] + speeds[:, :-1]) * self.cfg.dt, axis=1)], axis=1)

    def _ego_circles(self, traj: Trajectory, s0: float, speeds: np.ndarray):
        s = np.clip(s0 + self._dist(speeds), traj.s[0], traj.s[-1])  # (P, T)
        x, y = np.interp(s, traj.s, traj.xy[:, 0]), np.interp(s, traj.s, traj.xy[:, 1])
        seg_yaw = np.arctan2(np.diff(traj.xy[:, 1]), np.diff(traj.xy[:, 0]))
        yaw = seg_yaw[np.clip(np.searchsorted(traj.s, s, side="right") - 1, 0, len(seg_yaw) - 1)]
        off = CIRCLE_OFFSETS * self.cfg.ego_half_length
        return x[..., None] + np.cos(yaw)[..., None] * off, y[..., None] + np.sin(yaw)[..., None] * off  # (P,T,N)

    def _ttc(self, traj, s0, speeds, objs, tmax, ego) -> tuple[list[float], list[int | None]]:
        """First-contact time per profile, and which object."""
        c = self.cfg
        P = len(speeds)
        ttc, who = [math.inf] * P, [None] * P
        if not objs:
            return ttc, who
        ex, ey = self._ego_circles(traj, s0, speeds)
        r_e = math.hypot(c.ego_half_length / N_CIRCLES, c.ego_half_width)
        xmin, xmax, ymin, ymax = ex.min(), ex.max(), ey.min(), ey.max()
        for o in objs:
            ped = o.kind in ("pedestrian", "cyclist")
            margin = c.margin_pedestrian if ped else (c.margin_static if o.kind == "static" else c.margin_vehicle)
            ooff = CIRCLE_OFFSETS * (o.length / 2)
            r_o = math.hypot(o.length / (2 * N_CIRCLES), o.width / 2)
            reach = r_e + r_o + margin
            clear = np.full((P, len(self.t)), np.inf)
            for ox, oy, oyaw in self._poses(o, tmax):
                if (ox.min() - reach - c.ego_half_length > xmax or ox.max() + reach + c.ego_half_length < xmin
                        or oy.min() - reach - c.ego_half_length > ymax or oy.max() + reach + c.ego_half_length < ymin):
                    continue
                oxs = ox[:, None] + np.cos(oyaw)[:, None] * ooff  # (T, N)
                oys = oy[:, None] + np.sin(oyaw)[:, None] * ooff
                d = np.hypot(ex[:, :, :, None] - oxs[None, :, None, :], ey[:, :, :, None] - oys[None, :, None, :])
                clear = np.minimum(clear, d.min(axis=(2, 3)) - r_e - r_o)
            hit = clear < margin
            for p in range(P):
                if hit[p].any():
                    tp = float(self.t[int(np.argmax(hit[p]))])
                    if tp < ttc[p]:
                        ttc[p], who[p] = tp, o.id
        return ttc, who

    def _reason(self, o: Track, ego: EgoState, traj: Trajectory) -> str:
        c = self.cfg
        if o.kind in ("pedestrian", "cyclist"):
            return "pedestrian"
        dx, dy = o.x - ego.x, o.y - ego.y
        cy, sy = math.cos(ego.yaw), math.sin(ego.yaw)
        rel_f, rel_l = cy * dx + sy * dy, -sy * dx + cy * dy
        lane = traj.info.get("lane_ref")
        if lane is not None and o.id in lane["objects"]:
            rel_l = lane["objects"][o.id][1] - lane["ego_d"]
        if rel_f < -c.ego_half_length:
            return "merge_side"
        moving = math.hypot(o.vx, o.vy) > 0.5
        dh = abs(_wrap(o.yaw - ego.yaw))
        if moving and math.radians(45) <= dh <= math.radians(135):
            return "crossing"
        if abs(rel_l) >= c.lane_half_width:
            return "oncoming" if moving and dh > math.radians(135) else "merge_side"
        return "front"

    def _override(self, traj, s0, speeds, k, reason, obj, ttc_plan, ttc_k) -> Trajectory:
        c = self.cfg
        v_k, dist = speeds[k], self._dist(speeds[k:k + 1])[0]
        # lattice convention (D-042): each geometry point carries the speed the profile has 0.5 s after reaching it
        rel = traj.s - s0
        dm = np.maximum.accumulate(dist)
        uniq, first = np.unique(dm, return_index=True)
        t_of_s = np.interp(rel, uniq, self.t[first], left=0.0, right=self.t[-1]) if len(uniq) > 1 else np.zeros_like(rel)
        v = np.interp(t_of_s + c.preview_s, self.t, v_k)
        if v_k[-1] < 1e-3:
            v[rel > dist[-1]] = 0.0
        v = np.minimum(v, traj.v)
        info = dict(traj.info)
        info.update({"t_plan": self.t, "v_plan": v_k,
                     "s_plan": float(np.asarray(traj.info.get("s_plan", [0.0]))[0]) + dist,
                     "planner_v_plan": traj.info.get("v_plan")})
        self.debug = self._dbg(True, k, reason, obj, ttc_plan, ttc_k)
        return Trajectory(xy=traj.xy, s=traj.s, v=v, id=traj.id, info=info)

    @staticmethod
    def _dbg(active, k, reason, obj, ttc_plan, ttc_k) -> dict:
        return {"safety_active": active, "safety_profile": PROFILES[k], "safety_reason": reason, "safety_obj": obj,
                "ttc_planned": ttc_plan, "ttc_chosen": ttc_k}
