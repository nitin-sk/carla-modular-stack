#!/usr/bin/env bash
# Phase 4 source B (D-051): Traffic Manager autopilot ego, one fresh CARLA per town (same flags as the evaluator's),
# stopped by PID. Usage: scripts/collect_autopilot.sh <total_kept> <seed> [town ...]   (default: Town12 + 10 others)
set -u
TOTAL=$1 SEED=$2; shift 2
TOWNS=${*:-"Town12 Town01 Town02 Town03 Town04 Town05 Town06 Town07 Town10HD Town11 Town15"}
PORT=30010 TM_PORT=50010 EPISODE_S=${EPISODE_S:-150}
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"
CARLA_ROOT=${CARLA_ROOT:-$HOME/av/carla} B2D_ROOT=${B2D_ROOT:-$HOME/av/Bench2Drive}
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json  # D-002
export PYTHONPATH="$CARLA_ROOT/PythonAPI/carla:$B2D_ROOT/leaderboard:$B2D_ROOT/scenario_runner:$REPO"
OUT=${OUT:-data/collect/B/seed$SEED}; mkdir -p "$OUT"  # OUT override: scratch checks
TARGETS=$(python -c "import sys;from perception.collect_autopilot import town_targets;t=town_targets(int(sys.argv[1]),sys.argv[2].split());print(' '.join(f'{k}={v}' for k,v in t.items()))" "$TOTAL" "$TOWNS")
for tv in $TARGETS; do
  town=${tv%=*} kept=${tv#*=}
  "$CARLA_ROOT/CarlaUE4.sh" -RenderOffScreen -nosound -carla-rpc-port=$PORT -graphicsadapter=0 > "$OUT/$town.carla.log" 2>&1 &
  sleep 20
  python perception/collect_autopilot.py --town "$town" --kept "$kept" --seed "$SEED" --out "$OUT" \
    --episode-s "$EPISODE_S" --port $PORT --tm-port $TM_PORT > "$OUT/$town.log" 2>&1
  rc=$?
  for pid in $(pgrep -f "carla-rpc-port=$PORT( |$)"); do kill "$pid" 2>/dev/null; done
  sleep 5
  echo "[collect_B] $town target $kept exit $rc frames $(find "$OUT/frames" -name "${town}_s${SEED}_*" -type d -exec sh -c 'ls "$1" | wc -l' _ {} \; | paste -sd+ | bc)"
done
