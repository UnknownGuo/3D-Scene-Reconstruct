#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
name="${1:-tree}"
trap 'echo $? > "$W/logs/$name.exit"' EXIT
date -u
for s in plymouth village_farm;do (
  source "$W/env.sh" "$s"
  "$V" -u "$W/src/tree_trial.py" "$W/experiments/$name"
);done
date -u
