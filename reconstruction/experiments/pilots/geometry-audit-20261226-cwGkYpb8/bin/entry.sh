#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/..";source env.sh
trap 'echo $? >"$W/logs/entry.exit"' EXIT
for s in village_farm industrial vineyard b_block reservoir plymouth; do (
 source "$W/env.sh" "$s"
 "$V" -u "$W/src/entry_scan.py"
);done
