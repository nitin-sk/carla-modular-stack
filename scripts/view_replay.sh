#!/usr/bin/env bash
# Watch a recorded route in a visible CARLA window, the spectator following the hero car.
#   scripts/view_replay.sh <run_dir> <route_id> [speed]       e.g. scripts/view_replay.sh results/b4_dev 26370 2
#   SEED=1 scripts/view_replay.sh ...                          (default seed 0)
# Refuses to start if any CARLA server is running (a benchmark may be using it). Stops only the CARLA it started,
# by PID (never pkill -f). The finalized run is read-only: the log is decompressed into results/scratch/replay/.
set -euo pipefail
[ $# -ge 2 ] || { echo "usage: $0 <run_dir> <route_id> [speed]"; exit 2; }
RUN=$1; ROUTE=$2; SPEED=${3:-1.0}; SEED=${SEED:-0}; PORT=${PORT:-2000}
cd "$(dirname "$0")/.."
if [ -n "$(ps -C CarlaUE4-Linux-Shipping,CarlaUE4.sh -o pid= || true)" ]; then
  echo "CARLA is already running (maybe a benchmark). Not starting a second one."; exit 1
fi
source ~/miniforge3/etc/profile.d/conda.sh && conda activate av
CARLA_ROOT=${CARLA_ROOT:-$HOME/av/carla}
mkdir -p results/scratch/replay
# Visible window: no -RenderOffScreen. VK_ICD_FILENAMES pins the NVIDIA GPU (D-002); on this Wayland hybrid laptop
# the Intel iGPU owns the screen, so presenting a window also needs PRIME offload (SYSTEM_REPORT row 7).
QUALITY=${QUALITY:-Low}
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json __NV_PRIME_RENDER_OFFLOAD=1 \
__VK_LAYER_NV_optimus=NVIDIA_only __GLX_VENDOR_LIBRARY_NAME=nvidia \
  setsid "$CARLA_ROOT/CarlaUE4.sh" -nosound -quality-level="$QUALITY" -ResX=1280 -ResY=720 -windowed \
  -carla-rpc-port="$PORT" < /dev/null > results/scratch/replay/carla.log 2>&1 &
# setsid + </dev/null: detached from the terminal, so a windowed UE4 is never stopped by job control (it hung under
# `timeout` without this). setsid does not fork here (a background job is not a group leader), so $! is CarlaUE4.sh.
LAUNCHER=$!
cleanup() {
  for p in $(ps -C CarlaUE4-Linux-Shipping -o pid=,ppid= | awk -v l="$LAUNCHER" '$2==l {print $1}') "$LAUNCHER"; do
    kill "$p" 2>/dev/null || true
  done
}
trap cleanup EXIT INT TERM
# Readiness: wait for the RPC port to LISTEN before creating a client. A carla.Client created before the server
# listens can block forever despite set_timeout (that hung this script). Then one bounded version check.
for i in $(seq 1 90); do
  (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null && break
  kill -0 "$LAUNCHER" 2>/dev/null || { echo "CARLA exited during startup; see results/scratch/replay/carla.log"; exit 1; }
  sleep 2
done
sleep 5  # the port opens slightly before the world is ready
timeout 60 python -c "import carla, sys; c = carla.Client('localhost', $PORT); c.set_timeout(30); print('CARLA', c.get_server_version())" \
  || { echo "CARLA did not answer on port $PORT"; exit 1; }
PYTHONPATH="$CARLA_ROOT/PythonAPI/carla:${PYTHONPATH:-}" \
  python scripts/replay_follow.py "$RUN" "$ROUTE" --speed "$SPEED" --seed "$SEED" --port "$PORT"
if [ -t 0 ]; then read -rp "Replay done. Press Enter to close CARLA... "; fi
