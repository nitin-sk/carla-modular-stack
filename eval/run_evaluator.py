"""Run Bench2Drive's leaderboard_evaluator.py unmodified, after setting the scenario RNG seed (D-016).

Why: the evaluator's only seed option (--traffic-manager-seed) seeds the Traffic Manager. All scenario
randomness (background traffic, scenario actors, flows, pedestrians, obstacles) comes from
`CarlaDataProvider._rng`, a class attribute seeded from `CarlaDataProvider._random_seed = 2000` and
re-created from that attribute in `cleanup()` before every route. Setting the class attribute once,
before the evaluator starts, therefore applies the seed to every route.

Seed mapping (run_b2d.sh): seed k → --traffic-manager-seed k, scenario seed 2000 + k.
Seed 0 ⇒ TM 0 and scenario 2000 = exactly the official protocol (both are Bench2Drive's defaults).

Usage (from run_b2d.sh):  python eval/run_evaluator.py --scenario-seed 2001 -- <evaluator args…>
"""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path


def main() -> None:
    argv = sys.argv[1:]
    if len(argv) < 3 or argv[0] != "--scenario-seed" or argv[2] != "--":
        sys.exit("usage: run_evaluator.py --scenario-seed N -- <leaderboard_evaluator args>")
    seed = int(argv[1])

    import numpy.random as npr
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider

    CarlaDataProvider._random_seed = seed
    CarlaDataProvider._rng = npr.RandomState(seed)  # same type the class uses (`random` = numpy.random there)

    # Record what was ACTUALLY applied, from inside the evaluator process.
    out = os.environ.get("B2D_RESULTS_DIR")
    if out:
        with open(Path(out) / "provenance.txt", "a") as f:
            f.write(f"scenario_rng_applied: {CarlaDataProvider._random_seed} (eval/run_evaluator.py)\n")

    evaluator = Path(os.environ["LEADERBOARD_ROOT"]) / "leaderboard" / "leaderboard_evaluator.py"
    sys.argv = [str(evaluator), *argv[3:]]
    runpy.run_path(str(evaluator), run_name="__main__")


if __name__ == "__main__":
    main()
