"""Readers for our agent's per-route logs, with explicit candidate states (D-033).

Candidate `feasible` codes in <route>_candidates.npz:
  0 = rejected (reason in `reason`), 1 = feasible (collision-checked), 2 = unchecked: passed every cheap check, but
  its collision status was never computed because it could not beat the chosen candidate (lazy checks, D-033).
Logs written before D-033 (B1 v0 = b1_dev) only contain 0/1, where 1 meant "checked and feasible". So:
  - never treat 2 as feasible or as rejected;
  - tick CSV `n_feasible` counts only verified candidates, so from D-033 on it is a LOWER bound: compare v0 and v2
    on outcomes (chosen kind, fallback, speed, progress), not on feasible counts.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

STATES = {0: "rejected", 1: "feasible", 2: "unchecked"}


def load_candidates(path: str | Path) -> dict[str, np.ndarray]:
    z = np.load(path, allow_pickle=True)
    out = {k: z[k] for k in z.files}
    codes = out["feasible"].astype(int)
    unknown = set(np.unique(codes)) - set(STATES)
    if unknown:
        raise ValueError(f"{path}: unknown feasible codes {sorted(unknown)}")
    out["state"] = np.array([STATES[c] for c in codes])
    out["kind_name"] = out["kinds"][out["kind"]]
    out["lazy_checks"] = bool((codes == 2).any())  # this log comes from a lazy (D-033) planner
    return out
