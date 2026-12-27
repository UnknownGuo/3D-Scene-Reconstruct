#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
trap 'echo $? > "$W/logs/tree_fix.exit"' EXIT
for s in plymouth village_farm;do (
 mkdir -p "$W/experiments/tree_fix/$s"
 source "$W/env.sh" "$s"
 "$V" -u "$W/src/tree_anchor.py" "$W/experiments/tree_fix"
);done
for s in plymouth village_farm;do (
 mkdir -p "$W/experiments/tree_slope/$s"
 source "$W/env.sh" "$s"
 "$V" -u "$W/src/tree_slope.py" "$W/experiments/tree_slope"
);done
