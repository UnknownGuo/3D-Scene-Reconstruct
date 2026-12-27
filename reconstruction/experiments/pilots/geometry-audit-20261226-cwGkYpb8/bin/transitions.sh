#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/..";source env.sh
trap 'echo $? >"$W/logs/transitions.exit"' EXIT
for s in village_farm plymouth; do (
 source "$W/env.sh" "$s"
 "$V" -u "$W/src/transitions.py"
);done
