#!/usr/bin/env bash
# Offscreen CARLA + render_camera.py for each (route, start, duration) given, then stop CARLA by PID.
#   scripts/demo/render_camera.sh <run_dir> <out_root> <route>:<start>:<duration> [...]
# Refuses to start if any CARLA is already running (a benchmark job may be using it).
# Give ONE route per call: a second replay on the same server segfaulted CARLA (Town12 → Town12, Phase 6).
set -euo pipefail
RUN=$1; OUT=$2; shift 2
PORT=${PORT:-2000}
cd "$(dirname "$0")/../.."
if [ -n "$(ps -C CarlaUE4-Linux-Shipping,CarlaUE4.sh -o pid= || true)" ]; then
  echo "CARLA is already running; not starting another (a benchmark job may be using it)."; exit 1
fi
mkdir -p "$OUT"
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json setsid "$CARLA_ROOT/CarlaUE4.sh" -RenderOffScreen -nosound \
  -quality-level=Epic -carla-rpc-port="$PORT" < /dev/null > "$OUT/carla.log" 2>&1 &
LAUNCHER=$!
cleanup() {
  for p in $(ps -C CarlaUE4-Linux-Shipping -o pid=,ppid= | awk -v l="$LAUNCHER" '$2==l {print $1}') "$LAUNCHER"; do
    kill "$p" 2>/dev/null || true
  done
  # wait until the server has really exited, so a following launch doesn't see a CARLA still shutting down
  for _ in $(seq 30); do [ -z "$(ps -C CarlaUE4-Linux-Shipping -o pid= || true)" ] && break; sleep 1; done
}
trap cleanup EXIT INT TERM
for _ in $(seq 120); do (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null && break; sleep 1; done
sleep 5
for spec in "$@"; do
  IFS=: read -r ROUTE START DUR <<< "$spec"
  python scripts/demo/render_camera.py "$RUN" "$ROUTE" "$OUT/$ROUTE" --start "$START" --duration "$DUR" --port "$PORT"
done
