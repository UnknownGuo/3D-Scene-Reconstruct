#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
trap 'echo $? > "$W/logs/ablations.exit"' EXIT
date -u
(
source "$W/env.sh" plymouth
for variant in both cut boxes;do
 "$V" -u "$W/src/trial_v2.py" "$W/experiments/v2_$variant" "$variant" B014
done
)
date -u
