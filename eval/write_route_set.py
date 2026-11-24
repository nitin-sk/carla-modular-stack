"""Write <seed dir>/route_set.json: the route ids a run INTENDS to evaluate (called by run_matrix.sh).

Lets analysis tell 'missing after retries' (intended, no record → counts 0, official rule) from
'not run' (never part of this run). Refuses to change an existing route set (no mixing on resume).

Usage: python eval/write_route_set.py <path> <set name> "<comma-separated ids, empty = all 220>"
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.b2d import load_routes


def main() -> int:
    path, name, subset = Path(sys.argv[1]), sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else ""
    ids = subset.split(",") if subset else [r.id for r in load_routes()]
    new = {"set": name, "ids": ids}
    if path.exists() and json.loads(path.read_text()) != new:
        sys.exit(f"{path} exists with a different route set; refusing to mix route sets in one seed folder")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(new, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
