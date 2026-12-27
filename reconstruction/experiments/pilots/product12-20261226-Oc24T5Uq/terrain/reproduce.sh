#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source ../env.sh
cd "$P/terrain"
mode=${1:-frozen}
case "$mode" in full|frozen) ;;*)echo 'usage: bash reproduce.sh [full|frozen]';exit 2;;esac
unset TERRAIN_FINAL TERRAIN_REPLAY RAY_AUDIT INPUT_FOLDER INPUT_RAYS FOCUSED GUARDED REFINEMENT_FOLDER TERRAIN_VERSION BUILD_FOLDER
mkdir -p logs
file=$(mktemp "$PWD/logs/rebuild-XXXXXXXX")
echo "$file"
bash replay.sh "$mode" | tee "$file"
read -r m dest < "$file"
test "$m" == "$mode"
exec bash post4h.sh "$mode" "$dest"
