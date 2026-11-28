#!/usr/bin/env bash
# Phase 4 collection, sources A and C (D-051): B0 drives Bench2Drive route files with the collector on
# (configs/collect_b0.yaml). Chunks of 10 routes per CARLA process (D-021); a failed chunk is logged, the rest go on.
# Usage: scripts/collect_routes.sh <label> <routes.xml> <seed> [chunk]   → data/collect/<label>/seed<k>/partNN/
set -u
LABEL=$1 XML=$2 SEED=$3 CHUNK=${4:-10}
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"
IDS=$(python3 -c "import sys,xml.etree.ElementTree as ET;print(' '.join(r.get('id') for r in ET.parse(sys.argv[1]).getroot().iter('route')))" "$XML")
set -- $IDS; n=0; part=0
while [ $# -gt 0 ]; do
  sub=""; for _ in $(seq "$CHUNK"); do [ $# -gt 0 ] || break; sub="${sub:+$sub,}$1"; shift; done
  part=$((part+1)); out=$(printf "data/collect/%s/seed%s/part%02d" "$LABEL" "$SEED" "$part")
  mkdir -p "$(dirname "$out")"
  eval/run_b2d.sh --routes "$XML" --agent "$REPO/agent/b2d_agent.py" --config "$REPO/configs/collect_b0.yaml" \
    --subset "$sub" --out "$out" --seed "$SEED" > "$out.log" 2>&1
  echo "[collect] $LABEL seed$SEED part$part exit $? frames $(find "$out/frames" -name '*.npz' 2>/dev/null | wc -l)"
done
