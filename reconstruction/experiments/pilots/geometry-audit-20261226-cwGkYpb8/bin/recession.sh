#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/..";source env.sh
trap 'echo $? >"$W/logs/recession.exit"' EXIT
for s in village_farm industrial vineyard b_block reservoir plymouth; do (
 source "$W/env.sh" "$s"
 "$V" -u "$W/src/recession.py"
 "$V" -u "$W/src/neighbours.py" recession
);done
