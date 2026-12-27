#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/..";source env.sh
trap 'echo $? >"$W/logs/identity.exit"' EXIT
for s in industrial vineyard village_farm b_block reservoir plymouth; do (
 source "$W/env.sh" "$s"
 "$V" -u "$W/src/identity_scan.py"
);done
