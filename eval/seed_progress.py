"""Progress of one seed folder across its evaluator invocations (called by eval/run_matrix.sh; D-021).

A seed folder holds one evaluator run per part (`part01/`, `part02/`, …: each a fresh CARLA with an explicit
route list) plus at most one `retry1/` for routes whose first attempt crashed the simulator. This module
answers, from the records on disk:

  remaining <seed dir> [chunk]   ids intended (route_set.json) but not recorded in any part, in route-file
                                 order, at most `chunk` of them (0 = all), comma-separated
  recorded  <seed dir>           number of intended routes that have a first-attempt record
  simcrash  <seed dir>           ids whose first-attempt record is 'Failed - Simulation crashed' (retry candidates)

Bench2Drive's own `--resume` is deliberately not used to continue after a crash: it rewinds to the first
record whose status is Failed / Simulation crashed / Agent crashed and re-runs (and overwrites) everything
from there (leaderboard/utils/route_indexer.py), which would drop first attempts and re-run agent crashes.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.analyze import SIM_CRASH, load_records
from eval.b2d import load_routes


def intended(seed_dir: Path) -> list[str]:
    ids = set(json.loads((seed_dir / "route_set.json").read_text())["ids"])
    return [r.id for r in load_routes() if r.id in ids]  # route-file order, like the evaluator


def attempts(seed_dir: Path) -> dict[str, int]:
    """How often each route was started ('Preparing …') in first-attempt evaluator logs (retry folders excluded)."""
    n: dict[str, int] = {}
    for log in seed_dir.rglob("evaluator.log"):
        if any(part.startswith("retry") for part in log.relative_to(seed_dir).parts[:-1]):
            continue
        for rid in re.findall(r"Preparing RouteScenario_(\d+) ", log.read_text(errors="replace")):
            n[rid] = n.get(rid, 0) + 1
    return n


def remaining(seed_dir: Path, chunk: int = 0) -> list[str]:
    """Unrecorded intended routes. A route already started twice without a record (an unrecorded crash and its
    one retry, D-021) is not offered again: it stays missing and counts 0 (official rule)."""
    done, tried = load_records([seed_dir]), attempts(seed_dir)
    left = [r for r in intended(seed_dir) if r not in done and tried.get(r, 0) < 2]
    return left[:chunk] if chunk > 0 else left


def recorded(seed_dir: Path) -> int:
    done = load_records([seed_dir])
    return sum(r in done for r in intended(seed_dir))


def simcrash(seed_dir: Path) -> list[str]:
    done = load_records([seed_dir])
    return [r for r in intended(seed_dir) if r in done and SIM_CRASH in done[r]["status"]]


def main() -> int:
    cmd, seed_dir = sys.argv[1], Path(sys.argv[2])
    if cmd == "remaining":
        print(",".join(remaining(seed_dir, int(sys.argv[3]) if len(sys.argv) > 3 else 0)))
    elif cmd == "recorded":
        print(recorded(seed_dir))
    elif cmd == "simcrash":
        print(",".join(simcrash(seed_dir)))
    else:
        sys.exit(f"unknown command {cmd}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
