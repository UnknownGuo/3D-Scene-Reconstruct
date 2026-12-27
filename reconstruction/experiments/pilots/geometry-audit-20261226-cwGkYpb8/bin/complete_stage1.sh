#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
trap 'echo $? > "$W/logs/complete1.exit"' EXIT
date -u
(
 source "$W/env.sh" plymouth
 "$V" -u "$W/src/wing_trial.py" "$W/experiments/wing5"
)
"$V" -u src/cohort.py "$W/products/stage1/assessment"
bash bin/build_models.sh "$W/products/stage1/scenes" "$W/products/stage1/assessment"
date -u
