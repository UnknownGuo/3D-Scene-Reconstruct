#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/..";source env.sh
trap 'echo $? > "$W/logs/assemble2.exit"' EXIT
test "$(cat logs/choose2.exit)" == 0
export SECOND="$W/products/phase2"
bash bin/build_models.sh "$SECOND/scenes" "$SECOND/inputs/assessment" "$@"
