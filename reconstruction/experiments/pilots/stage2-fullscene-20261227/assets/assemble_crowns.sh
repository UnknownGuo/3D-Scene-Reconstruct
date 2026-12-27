#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$HOME/data3/3D-Reconstruction"
BASE="$ROOT/pipeline/pilots/product12-20261226-Oc24T5Uq"
BLENDER="$HOME/data3/tools/blender-5.2.2-linux-x64/blender"
FROZEN="$BASE/revision2/takeover_r5/release/extracted"
SAMPLE="$BASE/revision2/terrain/sample"
PROTOTYPE="$PWD/library/tree_small_02.crown.npz"
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
for site in "$@"; do
    original="$FROZEN/$site/stage2"
    foil="$original/model.blend"
    if [[ -n "${ASSET_BLENDER_BASE:-}" && -f "$ASSET_BLENDER_BASE/$site/model.blend" ]]; then
        foil="$ASSET_BLENDER_BASE/$site/model.blend"
    fi
    output_root="${ASSET_OUTPUT_ROOT:-$PWD/release}/$site"
    mkdir -p "$output_root"
    if [[ ! -e "$output_root/rt" ]]; then
        ln -s "$original/rt" "$output_root/rt"
    fi
    prior="$BASE/objects/runs/final4h/qa/${site}_trees.json"
    "$BLENDER" -b --factory-startup -t 2 --disable-autoexec "$foil" --python-exit-code 4 \
        --python "$PWD/apply_tree_detail.py" -- "$original/rt/manifest.json" \
        "$SAMPLE/$site.npz" "$prior" "$PROTOTYPE" "$output_root/model.blend"
done
