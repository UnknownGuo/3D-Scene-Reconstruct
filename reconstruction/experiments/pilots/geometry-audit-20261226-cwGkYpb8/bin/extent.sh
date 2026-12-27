#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
trap 'echo $? > "$W/logs/extent.exit"' EXIT
date -u
for s in village_farm vineyard plymouth industrial b_block reservoir;do (
 source "$W/env.sh" "$s"
 "$V" -u "$W/src/extent_trial.py" "$W/products/phase2/extent"
);done
date -u
