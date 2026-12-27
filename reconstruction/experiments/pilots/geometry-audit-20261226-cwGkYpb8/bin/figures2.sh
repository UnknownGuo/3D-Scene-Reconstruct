#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/..";source env.sh
trap 'echo $? > "$W/logs/figures2.exit"' EXIT
test "$(cat logs/reference2.exit)" == 0
"$V" -u src/figures2.py
for s in village_farm plymouth; do (
 source "$W/env.sh" "$s"
 "$V" -u "$W/src/figures2.py" "$s"
);done
