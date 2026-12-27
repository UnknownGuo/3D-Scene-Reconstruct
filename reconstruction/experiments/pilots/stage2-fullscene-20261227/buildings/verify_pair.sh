#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
paired="${1:?welded seven-scene input path}"
dest="${2:?new independent output path}"
receipts="${3:-$here/materials}"
source "$here/../../product12-20261226-Oc24T5Uq/env.sh"
export BLENDER_USER_CONFIG="$here/blender-config"
export DRJIT_NUM_THREADS=3
mkdir -p "$dest"
for site in $SITES; do
    src="$paired/$site"
    out="$dest/$site"
    receipt="$receipts/$site/receipt.json"
    if ! "$V" -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["material_buildings"])' "$receipt"; then
        continue
    fi
    mkdir -p "$out"
    "$BL" -t 3 -b "$src/model.blend" --python-exit-code 1 --python "$here/apply_blend.py" -- "$receipt" "$src/rt/materials.json" "$out/model.blend" "$out/blend_apply.json"
    "$BL" -t 3 -b "$out/model.blend" --python-exit-code 1 --python "$here/apply_blend.py" -- "$receipt" "$src/rt/materials.json" "$out/blend_cold.json" --verify
    "$V" "$here/apply_rt.py" "$src/rt" "$receipt" "$out/rt_material_split" "$out/rt_variant.json"
    if [[ -d "$out/rt_material_split" ]]; then
       "$RT" "$P/src/check_rt.py" "$out/rt_material_split" "$out/rt_cold.json"
    fi
done
