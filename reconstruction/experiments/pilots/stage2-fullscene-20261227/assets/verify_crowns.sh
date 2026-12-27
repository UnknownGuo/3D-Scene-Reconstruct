#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$HOME/data3/3D-Reconstruction"
BASE="$ROOT/pipeline/pilots/product12-20261226-Oc24T5Uq"
BLENDER="$HOME/data3/tools/blender-5.2.2-linux-x64/blender"
FROZEN="$BASE/revision2/takeover_r5/release/extracted"
ROOT_TO_CHECK="${ASSET_CHECK_ROOT:-$PWD/release_v3}"
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
for site in "$@"; do
    original="$FROZEN/$site/stage2"
    output="$ROOT_TO_CHECK/$site"
    "$BLENDER" -b --factory-startup -t 2 --disable-autoexec "$output/model.blend" \
        --python-exit-code 4 --python "$PWD/verify_crowns.py" -- "$original/rt/manifest.json" \
        "$BASE/revision2/terrain/sample/$site.npz" "$PWD/library/tree_small_02.crown.npz" \
        "$output/model.crowns.json" "$output/trees.reopen.json"
done
