"""Select the 20-route dev subset (Phase 1). Run ONCE; the output eval/dev20.json is frozen (D-012).

Why a dev subset: all tuning (cost weights, look-ahead, PID gains…) happens on these 20 routes only.
Headline numbers are reported on the full 220 AND on the 200 routes never used for tuning
(eval/analyze.py), so we can see whether tuning overfitted the dev routes.

Selection (deterministic, greedy, from the official v0.0.4 220-route set):
  constraints: 20 distinct scenario types; per-town caps (Town12 ≤ 6, Town13 ≤ 3, other towns ≤ 2)
  priority (lexicographic, highest first):
    1. number of abilities this route covers that are still below target
       (Overtaking/Merging/Emergency_Brake/Traffic_Signs ≥ 4, Give_Way ≥ 2: only 2 Give_Way types exist)
    2. its town is still below its minimum quota (Town12 ≥ 6, Town13 ≥ 3)
    3. town not used yet
    4. fewer routes already taken from this town
    5. seeded random tie-break (seed 0)
Why the quotas: Town12/13 hold 78 % of the eval routes and are the only home of 18 scenario types
(and large-map quirks, D-011). A first draft without minimum quotas picked only 2 + 2 routes
there (caps alone limit but don't guarantee). Quotas give 9/20 = 45 % large-map routes while the
other 11 still spread across the small towns.

Usage:  python eval/make_dev_subset.py            # prints the selection, refuses to overwrite
        python eval/make_dev_subset.py --write    # only if eval/dev20.json does not exist yet
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.b2d import EVAL_ROUTES, abilities_of, load_routes, official_ability_map

OUT = Path(__file__).resolve().parent / "dev20.json"
N = 20
SEED = 0
ABILITY_TARGET = {"Overtaking": 4, "Merging": 4, "Emergency_Brake": 4, "Give_Way": 2, "Traffic_Signs": 4}
TOWN_CAP = {"Town12": 6, "Town13": 3}
TOWN_MIN = {"Town12": 6, "Town13": 3}
DEFAULT_TOWN_CAP = 2


def select() -> list[dict]:
    routes = load_routes(EVAL_ROUTES)
    assert set(ABILITY_TARGET) == set(official_ability_map()), "ability names changed upstream"
    rng = random.Random(SEED)
    tiebreak = {r.id: rng.random() for r in sorted(routes, key=lambda r: int(r.id))}

    chosen: list = []
    used_types: set[str] = set()
    town_n: Counter = Counter()
    ability_n: Counter = Counter()
    while len(chosen) < N:
        cands = [r for r in routes
                 if r.scenario not in used_types and town_n[r.town] < TOWN_CAP.get(r.town, DEFAULT_TOWN_CAP)]
        if not cands:
            raise RuntimeError(f"ran out of candidates after {len(chosen)} routes")

        def key(r):
            under = sum(1 for a in abilities_of(r.scenario) if ability_n[a] < ABILITY_TARGET[a])
            below_min = town_n[r.town] < TOWN_MIN.get(r.town, 0)
            return (under, below_min, town_n[r.town] == 0, -town_n[r.town], tiebreak[r.id])

        best = max(cands, key=key)
        chosen.append(best)
        used_types.add(best.scenario)
        town_n[best.town] += 1
        for a in abilities_of(best.scenario):
            ability_n[a] += 1

    return [{"id": r.id, "town": r.town, "scenario": r.scenario, "abilities": abilities_of(r.scenario)}
            for r in sorted(chosen, key=lambda r: int(r.id))]


def ids_sha256(ids: list[str]) -> str:
    return hashlib.sha256(",".join(sorted(ids, key=int)).encode()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    sel = select()
    ids = [r["id"] for r in sel]
    for r in sel:
        print(f'{r["id"]:>6}  {r["town"]:<9} {r["scenario"]:<42} {",".join(r["abilities"])}')
    print("towns:", dict(Counter(r["town"] for r in sel)))
    print("abilities:", dict(Counter(a for r in sel for a in r["abilities"])))
    print("subset string:", ",".join(ids))
    print("sha256:", ids_sha256(ids))
    if args.write:
        if OUT.exists():
            print(f"{OUT} already exists. The dev subset is frozen (D-012); not overwriting.")
            return 1
        OUT.write_text(json.dumps({
            "description": "Frozen 20-route dev subset of bench2drive_0.0.4_val.xml. ALL tuning uses only these.",
            "source_routes": "leaderboard/data/bench2drive_0.0.4_val.xml",
            "selection": {"seed": SEED, "ability_target": ABILITY_TARGET, "town_cap": TOWN_CAP, "town_min": TOWN_MIN,
                          "default_town_cap": DEFAULT_TOWN_CAP, "script": "eval/make_dev_subset.py"},
            "ids_sha256": ids_sha256(ids),
            "subset": ",".join(ids),
            "routes": sel,
        }, indent=2) + "\n")
        print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
