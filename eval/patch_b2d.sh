#!/usr/bin/env bash
# patch_b2d.sh: make the Bench2Drive evaluator run on Python 3.10 (D-006).
#
# Python 3.9 removed xml.etree.ElementTree.Element.getchildren(). Bench2Drive calls it in 3 places
# in the route/scenario XML parsers. `list(elem)` returns exactly the same children, so behaviour
# is unchanged. Scoring code is not touched. Idempotent: safe to run repeatedly.
# This is a local, unpublished modification (see D-005: Bench2Drive is CC-BY-NC-ND).
set -euo pipefail
B2D_ROOT=${B2D_ROOT:-$HOME/av/Bench2Drive}
VERIFIED_COMMIT=55831bf   # the commit we audited; re-audit before patching anything newer

head=$(git -C "$B2D_ROOT" rev-parse --short=7 HEAD)
[ "$head" = "$VERIFIED_COMMIT" ] || { echo "Bench2Drive is at $head, patch verified for $VERIFIED_COMMIT. Re-audit first."; exit 1; }

FILES=(
  leaderboard/leaderboard/utils/route_parser.py
  scenario_runner/srunner/tools/route_parser.py
  scenario_runner/srunner/tools/scenario_parser.py
)
for f in "${FILES[@]}"; do
  # `scenario.getchildren()` -> `list(scenario)`
  sed -i -E 's/\b([A-Za-z_][A-Za-z_0-9]*)\.getchildren\(\)/list(\1)/g' "$B2D_ROOT/$f"
done

left=$(grep -rn "getchildren()" "$B2D_ROOT/leaderboard" "$B2D_ROOT/scenario_runner/srunner" --include=*.py \
       | grep -v "/tests/" || true)
[ -z "$left" ] || { echo "getchildren() still present:"; echo "$left"; exit 1; }
echo "Bench2Drive py3.10 patch applied. Diff vs upstream:"
git -C "$B2D_ROOT" diff --stat
