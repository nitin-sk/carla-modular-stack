#!/usr/bin/env bash
# run_matrix.sh: run one configuration over a route set for several seeds, analyse each seed on its own,
# then aggregate to mean ± spread (Phase 1; review note: seeds must not be pooled).
#
#   results/<name>/seed<k>/   results.json, recorder/*.log.zst, ticks/, provenance.txt, <config>.yaml,
#                             analysis.{json,md}          (one eval/run_b2d.sh run per seed, resumed on crashes)
#   results/<name>/summary.{json,md}                       (eval/aggregate_seeds.py)
#
# Names (D-018): real runs are b<k>_<label> (e.g. b0_dev, b3_full) and get FINALIZED when all seeds are done:
# MANIFEST.sha256 + read-only (eval/finalize_run.sh), after which nothing may write there without Nitin's OK.
# Everything else (diagnostics, plumbing, --config none, --set ids:...) must be named scratch/<label>.
#
# Route sets (all from the official v0.0.4 220-route file):
#   dev      the frozen 20-route dev subset (eval/dev20.json, D-012). The ONLY set used for tuning
#   heldout  the other 200 routes
#   all      all 220
#   ids:a,b  an explicit list (debugging / re-running specific routes; never for reported results)
#
# Seeds: seed k -> Traffic Manager seed k AND scenario RNG 2000+k (D-016). Seed 0 = the official protocol and is
# reported on its own; mean ± spread over seeds is the robustness number.
#
# Usage:
#   eval/run_matrix.sh --name b0_dev --config configs/b0.yaml --set dev --seeds "0 1 2"
#   eval/run_matrix.sh --name b0_full --config configs/b0.yaml --set all --seeds "0 1 2"
#   eval/run_matrix.sh --name scratch/plumbing --config none --agent scripts/align_check_agent.py --set ids:24906
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"
NAME="" CONFIG="" SET=dev SEEDS="0" AGENT=agent/b2d_agent.py PORT=30000 TM_PORT=50000 MAX_STALLS=3
while [ $# -gt 0 ]; do
  case $1 in
    --name) NAME=$2; shift 2 ;;    --config) CONFIG=$2; shift 2 ;;   --set) SET=$2; shift 2 ;;
    --seeds) SEEDS=$2; shift 2 ;;  --agent) AGENT=$2; shift 2 ;;     --port) PORT=$2; shift 2 ;;
    --tm-port) TM_PORT=$2; shift 2 ;; --max-stalls) MAX_STALLS=$2; shift 2 ;;
    *) echo "unknown arg $1"; exit 2 ;;
  esac
done
[ -n "$NAME" ] && [ -n "$CONFIG" ] || { echo "need --name and --config (use --config none only for diagnostics)"; exit 2; }
ROUTES=leaderboard/data/bench2drive_0.0.4_val.xml
RUN_DIR="$REPO/results/$NAME"

# ---- naming policy + immutability (D-018)
if [[ "$NAME" == scratch/* ]]; then
  REAL=0
elif [[ "$NAME" =~ ^b[0-5](_[A-Za-z0-9.-]+)*$ ]]; then
  REAL=1
  [ "$CONFIG" != none ] || { echo "real runs need a config; use --name scratch/... for diagnostics"; exit 2; }
  [[ "$SET" != ids:* ]] || { echo "--set ids:... is for debugging only; use --name scratch/..."; exit 2; }
else
  echo "--name must be b<k>_<label> (real run) or scratch/<label> (anything else)"; exit 2
fi
[ -f "$RUN_DIR/MANIFEST.sha256" ] && { echo "$RUN_DIR is finalized and immutable (D-018); ask Nitin before touching it."; exit 2; }

subset_for() {  # prints a comma-separated id list, or "" for all routes
  python - "$1" <<'EOF'
import json, sys
from pathlib import Path
from eval.b2d import load_routes
dev = json.loads(Path("eval/dev20.json").read_text())["subset"].split(",")
which = sys.argv[1]
if which == "dev":
    print(",".join(dev))
elif which == "heldout":
    print(",".join(r.id for r in load_routes() if r.id not in set(dev)))
elif which == "all":
    print("")
elif which.startswith("ids:"):
    ids = which[4:].split(",")
    known = {r.id for r in load_routes()}
    bad = [i for i in ids if i not in known]
    if bad:
        sys.exit(f"unknown route ids {bad}")
    print(",".join(ids))
else:
    sys.exit(f"unknown --set {which} (dev | heldout | all)")
EOF
}
SUBSET=$(subset_for "$SET")
EXPECTED=$( [ -z "$SUBSET" ] && echo 220 || echo "$SUBSET" | tr ',' '\n' | wc -l )

progress() {  # "<done> <total>" from the evaluator checkpoint, or "0 0"
  python - "$1" <<'EOF'
import json, sys
from pathlib import Path
p = Path(sys.argv[1]) / "results.json"
if not p.exists():
    print("0 0"); sys.exit()
c = json.loads(p.read_text())["_checkpoint"]
print(*c.get("progress", [0, 0]))
EOF
}

df -h "$REPO" | tail -1 | awk '{print "disk free before run: " $4}'
mkdir -p "$RUN_DIR"
for s in $SEEDS; do
  OUT="$RUN_DIR/seed$s"
  mkdir -p "$OUT"
  # Record the INTENDED route set before running, so analysis can tell "missing after retries"
  # (counts 0, official rule) from "not run" (never part of this run). Must not change on resume.
  python eval/write_route_set.py "$OUT/route_set.json" "$SET" "$SUBSET"
  stalls=0; attempt=0
  while :; do
    read -r done_before total < <(progress "$OUT")
    if [ "$total" -gt 0 ] && [ "$done_before" -ge "$total" ]; then break; fi
    attempt=$((attempt + 1))
    echo "[run_matrix] $NAME seed $s: attempt $attempt ($done_before/$EXPECTED routes done)"
    eval/run_b2d.sh --routes "$ROUTES" ${SUBSET:+--subset "$SUBSET"} --agent "$AGENT" --config "$CONFIG" \
      --seed "$s" --port "$PORT" --tm-port "$TM_PORT" --out "$OUT" > /dev/null 2>&1 || true
    read -r done_after total < <(progress "$OUT")
    if [ "$done_after" -le "$done_before" ]; then
      stalls=$((stalls + 1))
      echo "[run_matrix]   no progress (stall $stalls/$MAX_STALLS), see $OUT/evaluator.log"
      [ "$stalls" -ge "$MAX_STALLS" ] && { echo "[run_matrix]   giving up on seed $s: remaining routes count as missing (0)"; break; }
    else
      stalls=0
    fi
  done
  read -r d t < <(progress "$OUT")
  echo "[run_matrix] seed $s finished: $d/$t routes recorded"
  python eval/analyze.py "$OUT" --out "$OUT/analysis.json" > /dev/null
done

python eval/aggregate_seeds.py "$RUN_DIR"
echo
echo "[run_matrix] per-seed: $RUN_DIR/seed*/analysis.md | aggregate: $RUN_DIR/summary.md"
if [ "$REAL" = 1 ]; then eval/finalize_run.sh "$RUN_DIR"; fi
df -h "$REPO" | tail -1 | awk '{print "disk free after run: " $4}'; du -sh "$RUN_DIR"
