#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
date -u
trap 'echo $? > "$W/logs/round1.exit"' EXIT
mkdir -p "$W/experiments/regular"
sha256sum src/*.py > "$W/meta/run1_sources.txt"
for site in plymouth village_farm industrial b_block vineyard reservoir;do
 (
 source "$W/env.sh" "$site"
 "$V" -u "$W/src/trials.py" "$W/experiments/regular" both
 )
done
date -u
