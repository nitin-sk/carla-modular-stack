"""Logging only (B4, D-053): the learned BEV against the oracle BEV computed on the same tick, after the control
is decided. Pure function of its inputs; it reads, never writes (tests/test_oracle_logging.py).

Per tick: intersection and union cells of the vehicles and pedestrians channels (summed over a run they give the
online IoU per channel, RQ3); and, for the object the safety layer reacted to, how far the nearest oracle object
is: a "ghost" override is one whose learned object has no oracle object (of any kind) within GHOST_M.
"""

from __future__ import annotations

import math

import numpy as np

from core.types import BEV

GHOST_M = 2.0  # a 1 m pedestrian footprint + one cell of placement error on either side


def compare_to_oracle(learned: BEV, oracle: BEV, safety_obj) -> dict:
    out = {}
    for name in ("vehicles", "pedestrians"):
        a = learned.grid[learned.channels.index(name)] > 0.5
        b = oracle.grid[oracle.channels.index(name)] > 0.5
        out[f"iou_{name[:3]}_inter"] = int(np.count_nonzero(a & b))
        out[f"iou_{name[:3]}_union"] = int(np.count_nonzero(a | b))
    kind, d_any, d_same = "", math.nan, math.nan
    obj = next((o for o in learned.objects if o.id == safety_obj), None) if safety_obj is not None else None
    if obj is not None:
        kind = obj.kind
        d = [(math.hypot(o.x - obj.x, o.y - obj.y), o.kind) for o in oracle.objects]
        d_any = min((x for x, _ in d), default=math.inf)
        same = {"pedestrian": ("pedestrian", "cyclist")}.get(obj.kind, (obj.kind,))
        d_same = min((x for x, k in d if k in same), default=math.inf)
    out.update({"safety_obj_kind": kind, "safety_obj_oracle_m": d_any, "safety_obj_oracle_same_m": d_same,
                "safety_obj_ghost": int(obj is not None and d_any > GHOST_M)})
    return out
