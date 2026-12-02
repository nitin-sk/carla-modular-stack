#!/usr/bin/env bash
# finalize_run.sh: make a completed REAL run immutable (D-018).
#   1. MANIFEST.sha256: checksum of every file in the run, so any later change is detectable (eval/verify_run.sh)
#   2. FINALIZED.txt: when, and from which commit
#   3. chmod -R a-w: accidental overwrites/deletes (by any script or tool) fail with "Permission denied"
# Called by eval/run_matrix.sh after all seeds of a non-scratch run. Undoing it (chmod -R u+w) is a deliberate manual step.
set -euo pipefail
RUN_DIR=${1:?usage: finalize_run.sh <results/run_dir>}
REPO=$(cd "$(dirname "$0")/.." && pwd)
case $(realpath "$RUN_DIR") in
  "$REPO"/results/scratch/*) echo "refusing to finalize a scratch run: $RUN_DIR"; exit 2 ;;
esac
[ -f "$RUN_DIR/MANIFEST.sha256" ] && { echo "already finalized: $RUN_DIR"; exit 0; }
{
  echo "finalized: $(date -Is)"
  echo "git_commit: $(git -C "$REPO" rev-parse HEAD)"
  echo "files: $(find "$RUN_DIR" -type f | wc -l)"
  echo "This run is immutable (D-018). Verify: eval/verify_run.sh $RUN_DIR"
} > "$RUN_DIR/FINALIZED.txt"
(cd "$RUN_DIR" && find . -type f ! -name MANIFEST.sha256 -print0 | sort -z | xargs -0 sha256sum > MANIFEST.sha256)
chmod -R a-w "$RUN_DIR"
echo "finalized (read-only, $(wc -l < "$RUN_DIR/MANIFEST.sha256") files checksummed): $RUN_DIR"
