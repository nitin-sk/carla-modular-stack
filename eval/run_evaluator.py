"""Run Bench2Drive's leaderboard evaluator unmodified, with (1) the scenario RNG seed set and (2) per-route
wall-clock timing recorded.

(1) Seed (D-016). The evaluator's only seed option (--traffic-manager-seed) seeds the Traffic Manager. All
scenario randomness comes from `CarlaDataProvider._rng`, re-created from the class attribute
`CarlaDataProvider._random_seed` (default 2000) in `cleanup()` after every route. Setting that attribute once,
before the evaluator starts, applies the seed to every route. Mapping (run_b2d.sh): seed k → TM seed k,
scenario seed 2000 + k; seed 0 = exactly the official protocol.

(2) Timing (D-017). `results.json` only has the driving time per route (`duration_system`), not map loading or
scenario setup. We wrap `LeaderboardEvaluator._load_and_run_scenario` (load world → build scenario → set up
agent → drive → clean up) and `__init__` (CARLA launch + the evaluator's fixed 30 s sleep) with a timer and
append one JSON line per event to <results>/route_timing.jsonl. The evaluator's code is not changed: we import
it as a module, patch two methods on the class, and call its own `main()`.

Usage (from run_b2d.sh):  python eval/run_evaluator.py --scenario-seed 2001 -- <evaluator args…>
"""

from __future__ import annotations

import functools
import json
import os
import sys
import time
from pathlib import Path


def _log(event: dict) -> None:
    out = os.environ.get("B2D_RESULTS_DIR")
    if out:
        with open(Path(out) / "route_timing.jsonl", "a") as f:
            f.write(json.dumps(event) + "\n")


def _install_timing(le) -> None:
    cls = le.LeaderboardEvaluator
    orig_init, orig_route = cls.__init__, cls._load_and_run_scenario
    pid = os.getpid()

    @functools.wraps(orig_init)
    def timed_init(self, *a, **kw):
        t0 = time.perf_counter()
        orig_init(self, *a, **kw)
        _log({"event": "startup", "wall_s": round(time.perf_counter() - t0, 3), "pid": pid, "t": time.time()})

    @functools.wraps(orig_route)
    def timed_route(self, args, config):
        t0 = time.perf_counter()
        try:
            return orig_route(self, args, config)
        finally:
            _log({"event": "route", "route": str(config.name), "index": int(config.index), "town": str(config.town),
                  "wall_s": round(time.perf_counter() - t0, 3), "pid": pid, "t": time.time()})

    cls.__init__, cls._load_and_run_scenario = timed_init, timed_route


def main() -> None:
    argv = sys.argv[1:]
    if len(argv) < 3 or argv[0] != "--scenario-seed" or argv[2] != "--":
        sys.exit("usage: run_evaluator.py --scenario-seed N -- <leaderboard_evaluator args>")
    seed = int(argv[1])

    import numpy.random as npr
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider

    CarlaDataProvider._random_seed = seed
    CarlaDataProvider._rng = npr.RandomState(seed)  # same type the class uses (`from numpy import random`)

    out = os.environ.get("B2D_RESULTS_DIR")
    if out:  # record what was ACTUALLY applied, from inside the evaluator process
        with open(Path(out) / "provenance.txt", "a") as f:
            f.write(f"scenario_rng_applied: {CarlaDataProvider._random_seed} (eval/run_evaluator.py)\n")

    import leaderboard.leaderboard_evaluator as le  # the official module, unmodified

    _install_timing(le)
    sys.argv = [le.__file__, *argv[3:]]  # its argparse reads sys.argv
    le.main()  # what `if __name__ == '__main__': main()` would call


if __name__ == "__main__":
    main()
