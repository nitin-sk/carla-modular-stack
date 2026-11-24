#!/usr/bin/env bash
# verify_run.sh: check a finalized run against its MANIFEST.sha256 (D-018). Exit 0 = untouched.
set -euo pipefail
RUN_DIR=${1:?usage: verify_run.sh <results/run_dir>}
[ -f "$RUN_DIR/MANIFEST.sha256" ] || { echo "not finalized (no MANIFEST.sha256): $RUN_DIR"; exit 2; }
cd "$RUN_DIR"
extra=$(comm -13 <(sed 's/^[0-9a-f]*  //' MANIFEST.sha256 | sort) \
                 <(find . -type f ! -name MANIFEST.sha256 | sort))
sha256sum --quiet -c MANIFEST.sha256 && [ -z "$extra" ] && { echo "OK: $RUN_DIR unchanged"; exit 0; }
[ -n "$extra" ] && echo "files added after finalization:" && echo "$extra"
exit 1
