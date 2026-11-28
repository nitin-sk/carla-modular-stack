#!/usr/bin/env bash
# run_b2d.sh: run the Bench2Drive leaderboard evaluator on a route file with one of our agents.
#
# Why our own launcher instead of Bench2Drive's run_evaluation.sh:
#   - theirs hard-codes CARLA_ROOT=YOUR_CARLA_PATH and puts the py3.7 CARLA egg on PYTHONPATH,
#     which would shadow the working py3.10 pip `carla` in our env (D-001);
#   - we must export VK_ICD_FILENAMES so the CARLA server the evaluator spawns renders on the RTX (D-002);
#   - we store provenance (config, git commit, versions, seed) next to every result;
#   - output location policy (D-018): real runs only under results/b0…b5*/, everything else (diagnostics,
#     no-config agents, EXTRA_PYTHONPATH injection) only under results/scratch/; finalized runs are refused;
#   - the CARLA recorder is ALWAYS on: one .log per route in <out>/recorder/, replayable later with
#     client.replay_file() (D-013). Not optional, so no evaluation run can lack it.
# Bench2Drive files are used unmodified (their licence is CC-BY-NC-ND; see D-005).
#
# Usage:
#   eval/run_b2d.sh --routes <xml> --agent <py> [--config <yaml>] [--subset "id1,id2"] \
#                   [--out results/scratch/<name> | results/b<k>_<name>/seed<s>] [--track SENSORS|MAP] [--port 30000] [--tm-port 50000] [--seed 0] [--timeout 180]
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
B2D_ROOT=${B2D_ROOT:-$HOME/av/Bench2Drive}
CARLA_ROOT=${CARLA_ROOT:-$HOME/av/carla}
# --timeout: client/RPC + watchdog timeout in s. Hang detection only, never scoring (D-022: 600 -> 180).
ROUTES="" AGENT="" CONFIG="" SUBSET="" OUT="" TRACK=SENSORS PORT=30000 TM_PORT=50000 SEED=0 TIMEOUT=180
while [ $# -gt 0 ]; do
  case $1 in
    --routes) ROUTES=$2; shift 2 ;;  --agent) AGENT=$2; shift 2 ;;   --config) CONFIG=$2; shift 2 ;;
    --subset) SUBSET=$2; shift 2 ;;  --out) OUT=$2; shift 2 ;;       --track) TRACK=$2; shift 2 ;;
    --port) PORT=$2; shift 2 ;;      --tm-port) TM_PORT=$2; shift 2 ;; --seed) SEED=$2; shift 2 ;;
    --timeout) TIMEOUT=$2; shift 2 ;;
    *) echo "unknown arg $1"; exit 2 ;;
  esac
done
[ -n "$ROUTES" ] && [ -n "$AGENT" ] || { echo "need --routes and --agent"; exit 2; }
OUT=${OUT:-results/scratch/$(date +%Y%m%d_%H%M%S)}   # default: scratch (D-018)
# Absolute paths: the evaluator runs from the Bench2Drive root.
abs() { case $1 in /*) echo "$1" ;; *) echo "$REPO/$1" ;; esac; }
[ "$CONFIG" = "none" ] && CONFIG=""   # agents that take no config (e.g. diagnostics)
OUT=$(abs "$OUT"); AGENT=$(abs "$AGENT"); [ -n "$CONFIG" ] && CONFIG=$(abs "$CONFIG")
[ -z "$CONFIG" ] || [ -f "$CONFIG" ] || { echo "config not found: $CONFIG"; exit 2; }
[ -f "$AGENT" ] || { echo "agent not found: $AGENT"; exit 2; }
case $ROUTES in /*) ;; *) [ -f "$REPO/$ROUTES" ] && ROUTES="$REPO/$ROUTES" || ROUTES="$B2D_ROOT/$ROUTES" ;; esac
# ---- output location policy + immutability (D-018)
case "$OUT" in
  "$REPO"/results/scratch/*) KIND=scratch ;;
  "$REPO"/results/b[0-5]*/*|"$REPO"/results/b[0-5]*) KIND=real ;;
  "$REPO"/data/collect/*) KIND=data ;;  # Phase 4 perception data (D-051): never written twice
  *) echo "refusing --out $OUT: use results/scratch/... (tests), results/b<k>_.../ (real runs) or data/collect/... (perception data)"; exit 2 ;;
esac
if [ "$KIND" = data ] && [ -f "$OUT/results.json" ]; then
  echo "refusing --out $OUT: collected data already there (D-051)"; exit 2
fi
if [ "$KIND" = real ]; then
  [ -n "$CONFIG" ] || { echo "real runs need a config; diagnostics go to results/scratch/"; exit 2; }
  [ -z "${EXTRA_PYTHONPATH:-}" ] || { echo "EXTRA_PYTHONPATH (code injection) is only allowed for results/scratch/"; exit 2; }
fi
for d in "$OUT" "$(dirname "$OUT")"; do
  [ -f "$d/MANIFEST.sha256" ] && { echo "$d is a finalized, immutable run (D-018). Not writing to it."; exit 2; }
done
mkdir -p "$OUT" "$OUT/recorder"

# Refuse to run an unpatched evaluator on py3.10 (D-006): it would crash parsing the route XML.
if grep -q "getchildren()" "$B2D_ROOT/leaderboard/leaderboard/utils/route_parser.py"; then
  echo "Bench2Drive not patched for py3.10. Run eval/patch_b2d.sh first."; exit 1
fi

# ---- provenance (appended per attempt: run_matrix.sh resumes after CARLA crashes)
{
  echo "=== attempt started $(date -Is) ==="
  echo "date: $(date -Is)"
  echo "git_commit: $(git -C "$REPO" rev-parse HEAD 2>/dev/null)$(git -C "$REPO" diff --quiet 2>/dev/null || echo ' (dirty)')"
  echo "bench2drive_commit: $(git -C "$B2D_ROOT" rev-parse HEAD)"
  echo "bench2drive_local_diff: $(git -C "$B2D_ROOT" diff --shortstat) (expected: py3.10 getchildren patch only, D-006)"
  echo "routes: $ROUTES"; echo "subset: ${SUBSET:-all}"; echo "agent: $AGENT"; echo "config: ${CONFIG:-none}"
  echo "track: $TRACK"; echo "tm_seed: $SEED"; echo "client_timeout_s: $TIMEOUT (D-022)"
  echo "scenario_rng: $((2000 + SEED)) (seed k -> 2000+k; seed 0 = official protocol; set by eval/run_evaluator.py, D-016)"
  echo "extra_pythonpath: ${EXTRA_PYTHONPATH:-none}  (non-'none' = debugging/injection run, NOT a reportable result)"
  echo "carla: $(cat "$CARLA_ROOT/VERSION" 2>/dev/null | head -1)"
  echo "driver: $(nvidia-smi --query-gpu=driver_version --format=csv,noheader)"
  echo "python: $(python --version 2>&1)"
} >> "$OUT/provenance.txt"
if [ -n "$CONFIG" ]; then
  # Same config on every attempt; refuse to resume a folder with a different one.
  dst="$OUT/$(basename "$CONFIG")"
  if [ -f "$dst" ] && ! cmp -s "$CONFIG" "$dst"; then echo "config differs from $dst (resume with a changed config?)"; exit 2; fi
  cp "$CONFIG" "$dst"
fi

# ---- clean up stale servers on OUR port only (Bench2Drive's clean_carla.sh kills every CARLA)
pkill -f "carla-rpc-port=${PORT}( |$)" 2>/dev/null || true
sleep 2

export CARLA_ROOT
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
export PYTHONPATH="${EXTRA_PYTHONPATH:+$EXTRA_PYTHONPATH:}$CARLA_ROOT/PythonAPI/carla:$B2D_ROOT/leaderboard:$B2D_ROOT/scenario_runner:$REPO"
export SCENARIO_RUNNER_ROOT="$B2D_ROOT/scenario_runner" LEADERBOARD_ROOT="$B2D_ROOT/leaderboard"
export IS_BENCH2DRIVE=True SAVE_PATH="$OUT/agent_out"
export B2D_RESULTS_DIR="$OUT" B2D_ROUTES_FILE="$ROUTES"

cd "$B2D_ROOT"
set +e
# Official evaluator, unmodified, started through a wrapper that only sets the scenario RNG seed (D-016).
python "$REPO/eval/run_evaluator.py" --scenario-seed $((2000 + SEED)) -- \
  --routes="$ROUTES" ${SUBSET:+--routes-subset="$SUBSET"} --repetitions=1 \
  --track="$TRACK" --checkpoint="$OUT/results.json" --debug-checkpoint="$OUT/live_results.txt" \
  --agent="$AGENT" --agent-config="${CONFIG:-none}" --debug=0 --resume=True \
  --port="$PORT" --traffic-manager-port="$TM_PORT" --traffic-manager-seed="$SEED" --gpu-rank=0 --timeout="$TIMEOUT" \
  --record="$OUT/recorder" \
  2>&1 | tee -a "$OUT/evaluator.log"
rc=${PIPESTATUS[0]}
set -e

# The evaluator only kills CARLA on crash; always clean up our server.
pkill -f "carla-rpc-port=${PORT}( |$)" 2>/dev/null || true
echo "evaluator exit code: $rc" | tee -a "$OUT/provenance.txt"
n_rec=$(find "$OUT/recorder" -name '*.log' | wc -l)
raw=$(du -sb "$OUT/recorder" | cut -f1)
# Compress recorder logs (D-013): measured 16.1 MB -> 0.91 MB (17.6x) per route at zstd -3, lossless.
# To replay: zstd -d <file>.log.zst, then client.replay_file(<absolute path>, 0, 0, 0).
find "$OUT/recorder" -name '*.log' -exec zstd -q -3 -T0 --rm {} \;
echo "recorder logs: $n_rec files, raw $((raw / 1048576)) MB -> zstd $(du -sh "$OUT/recorder" | cut -f1)" \
  | tee -a "$OUT/provenance.txt"
exit $rc
