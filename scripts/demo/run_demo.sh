#!/usr/bin/env bash
# Rerun the three demo routes with the final stack + logging (Phase 6, D-058).
# configs/demo/b5_demo.yaml holds ${REPO} in dump_dir; the evaluator's working directory is the Bench2Drive folder,
# so the path must be absolute. This writes a resolved copy under results/scratch/demo/ and runs it there.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
mkdir -p results/scratch/demo
sed "s#\${REPO}#$REPO#g" configs/demo/b5_demo.yaml > results/scratch/demo/b5_demo.resolved.yaml
eval/run_matrix.sh --name scratch/demo/run --config results/scratch/demo/b5_demo.resolved.yaml \
  --set ids:17749,18490,26370 --seeds "0"
