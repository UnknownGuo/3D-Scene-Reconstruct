#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
trap 'echo $? > "$W/logs/assemble1.exit"' EXIT
date -u
d="$W/products/phase1"
mkdir -p "$d"
"$V" -u src/cohort.py "$d/assessment"
"$V" -u src/paired1.py "$d"
bash bin/build_models.sh "$d/scenes" "$d/assessment"
"$V" src/smoke_export.py "$d/scenes/industrial" "$d/rt_sample/industrial" B045 B046
"$V" src/smoke_export.py "$d/scenes/plymouth" "$d/rt_sample/plymouth" B014 B090
"$V" src/smoke_export.py "$d/scenes/village_farm" "$d/rt_sample/village_farm" B045
PYTHONPATH="" "$SIONNA_PY" src/smoke_load.py "$d/rt_sample/industrial" "$d/rt_sample/plymouth" "$d/rt_sample/village_farm"
"$V" src/visuals.py "$W/docs/assets" plots
for f in 'industrial all' 'plymouth all' 'village_farm all' 'vineyard all' 'b_block all';do
 (
 read -r -a args <<< "$f"
 source "$W/env.sh" "${args[0]}"
 "$V" "$W/src/visuals.py" "$W/docs/assets" "$d/assessment" "${args[@]:1}"
 )
done
date -u
