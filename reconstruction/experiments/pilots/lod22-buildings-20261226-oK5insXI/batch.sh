#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/runtime.sh"
site="$1"
case "$site" in
    industrial|vineyard|plymouth) parent="$CO" ;;
    b_block|village_farm|reservoir) parent="$CA"; export CORE="$CA/auto" PYTHONPATH="$X/src:$CA/auto" ;;
    *) echo "Unknown frozen job $site";exit 65 ;;
esac
test -s "$X/four.json"
mkdir -p "$X/batch/$site"
cd "$X/batch/$site"
phase=${2:-all}
if [[ "$phase" == catalog || "$phase" == all ]];then
    "$V" -u "$X/src/catalog.py" "$parent/release/$site"
fi
if [[ "$phase" == fit || "$phase" == all ]];then
    "$V" -u "$X/src/transfer.py" "${@:3}"
fi
if [[ "$phase" == views || "$phase" == all ]];then
    "$V" -u "$X/src/evaluate_scene.py" "${@:3}"
fi
if [[ "$phase" == adaptive || "$phase" == all ]];then
    "$V" -u "$X/src/adaptive.py" "${@:3}"
fi
if [[ "$phase" == export || "$phase" == all ]];then
    bash "$X/export_scene.sh"
fi
if [[ "$phase" == proof || "$phase" == all ]];then
    "$V" -u "$X/src/proof.py" "${@:3}"
fi
