#!/usr/bin/env bash
# soak_test.sh: CARLA stability test (Phase 0 acceptance: "runs >= 10 minutes without crashing").
# Starts a fresh server with our launch flags (see DECISIONS D-002), checks the AdditionalMaps
# load, then loops hello_drive for SOAK_MIN minutes while sampling GPU memory and temperature.
# Rerun after any driver update: it is the cheapest way to catch a regression.
#
# Usage: scripts/soak_test.sh [minutes=12] [outdir=results/scratch/soak]
# (results/phase0/ holds the cited Phase 0 measurements and is immutable, D-018.)
set -u
SOAK_MIN=${1:-12}
OUT=${2:-results/scratch/soak}
CARLA_ROOT=${CARLA_ROOT:-$HOME/av/carla}
mkdir -p "$OUT"
cd "$(dirname "$0")/.."

stop_carla() {
  # [g] trick: the pattern doesn't match this shell's own command line.
  pkill -f 'CarlaUE4-Linux-Shippin[g]' 2>/dev/null
  for _ in $(seq 1 40); do pgrep -f 'CarlaUE4-Linux-Shippin[g]' >/dev/null || return 0; sleep 0.5; done
  pkill -9 -f 'CarlaUE4-Linux-Shippin[g]'
}

stop_carla
# VK_ICD_FILENAMES: without it UE4 picked a non-NVIDIA Vulkan device on this hybrid laptop (D-002).
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json \
  "$CARLA_ROOT/CarlaUE4.sh" -RenderOffScreen -nosound -carla-rpc-port=2000 > "$OUT/carla_server.log" 2>&1 &
SERVER_PID=$!
echo "server pid $SERVER_PID, start $(date -Is)" | tee "$OUT/soak.log"
sleep 10

# GPU sampler: one CSV line every 15 s.
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,temperature.gpu,power.draw \
  --format=csv,noheader -l 15 > "$OUT/gpu.csv" &
SMI_PID=$!

python - <<'EOF' 2>&1 | tee -a "$OUT/soak.log"
import carla, time
c = carla.Client("localhost", 2000); c.set_timeout(180.0)
maps = sorted(m.split("/")[-1] for m in c.get_available_maps())
print("available maps:", maps)
for town in ("Town12", "Town13"):
    t = time.time(); w = c.load_world(town)
    print(f"loaded {town}: {len(w.get_map().get_spawn_points())} spawn points in {time.time()-t:.1f}s")
EOF

END=$(( $(date +%s) + SOAK_MIN * 60 )); i=0; fails=0
while [ "$(date +%s)" -lt "$END" ]; do
  for npcs in 0 40; do
    s=$(( i % 3 ))
    line=$(python scripts/hello_drive.py --town Town03 --npcs $npcs --seed $s 2>&1 | tail -1)
    echo "$(date +%T) npcs=$npcs seed=$s $line" | tee -a "$OUT/soak.log"
    [ $i -lt 3 ] && echo "$line" > "$OUT/hello_${npcs}npc_seed${s}.json"
    echo "$line" | grep -q '"town"' || fails=$((fails+1))
    kill -0 $SERVER_PID 2>/dev/null || { echo "SERVER DIED at $(date -Is)" | tee -a "$OUT/soak.log"; break 2; }
  done
  i=$((i+1))
done

kill $SMI_PID 2>/dev/null
alive=no; kill -0 $SERVER_PID 2>/dev/null && alive=yes
echo "end $(date -Is) | server alive: $alive | client failures: $fails | loops: $i" | tee -a "$OUT/soak.log"
awk -F', ' '{gsub(/ MiB/,"",$2); gsub(/ C/,"",$4); if($2>m)m=$2; if($4>t)t=$4} END{print "peak GPU mem MiB:", m, "| peak temp C:", t}' "$OUT/gpu.csv" | tee -a "$OUT/soak.log"
