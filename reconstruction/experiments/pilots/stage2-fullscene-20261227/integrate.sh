#!/usr/bin/env bash
set -euo pipefail
umask 077
branch=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$branch/../product12-20261226-Oc24T5Uq/env.sh"
export BLENDER_USER_CONFIG="$branch/blender-config" DRJIT_NUM_THREADS=3
source_scene="$P/revision2/takeover_r5/release/extracted"
if [[ $# == 0 ]]; then set -- $SITES; fi
for site in "$@"; do
    input="$branch/candidate_v2/$site"
    test -f "$input/cold.json"
    dest="$branch/integrated/$site"
    mkdir -p "$dest"
    if [[ ! -d "$dest/rt" ]]; then
        cp -al "$input/rt" "$dest/rt"
        cp -a "$input/"{cold,optimization,load_options,rt_check,terrain_audit}.json "$dest/"
        mv "$dest/cold.json" "$dest/terrain_blender_cold.json"
    fi
    if [[ ! -f "$dest/model.blend" ]]; then
        nice -n 12 "$BL" -b --factory-startup -t 3 --disable-autoexec "$input/model.blend" --python-exit-code 4 \
            --python "$branch/assets/apply_tree_detail.py" -- "$source_scene/$site/stage2/rt/manifest.json" \
            "$P/revision2/terrain/sample/$site.npz" "$P/objects/runs/final4h/qa/${site}_trees.json" \
            "$branch/assets/library/tree_small_02.crown.npz" "$dest/model.blend"
    fi
    if [[ ! -f "$dest/material_overlay.json" ]]; then
        receipt="$branch/buildings/materials_v2/$site/receipt.json"
        case "$site" in
            industrial|vineyard|village_farm)
                nice -n 12 "$BL" -b --factory-startup -t 3 --disable-autoexec "$dest/model.blend" --python-exit-code 4 \
                    --python "$branch/buildings/apply_blend.py" -- "$receipt" "$dest/rt/materials.json" \
                    "$dest/roof_applied.blend" "$dest/material_overlay.json"
                nice -n 12 "$BL" -b --factory-startup -t 3 --disable-autoexec "$dest/roof_applied.blend" --python-exit-code 4 \
                    --python "$branch/buildings/apply_blend.py" -- "$receipt" "$dest/rt/materials.json" \
                    "$dest/material_blender_cold.json" --verify
                mv "$dest/roof_applied.blend" "$dest/model.blend"
                nice -n 12 "$V" "$branch/buildings/apply_rt.py" "$dest/rt" "$receipt" "$dest/rt_material_split" "$dest/material_rt_variant.json"
                if [[ -d "$dest/rt_material_split" ]]; then
                    nice -n 12 "$RT" "$P/src/check_rt.py" "$dest/rt_material_split" "$dest/material_rt_cold.json"
                fi
                ;;
        esac
    fi
    if [[ ! -f "$dest/display_cold.json" ]]; then
        nice -n 12 "$BL" -b --factory-startup -t 3 --disable-autoexec "$dest/model.blend" --python-exit-code 4 \
            --python "$branch/assets/verify_crowns.py" -- "$source_scene/$site/stage2/rt/manifest.json" \
            "$P/revision2/terrain/sample/$site.npz" "$branch/assets/library/tree_small_02.crown.npz" \
            "$dest/model.crowns.json" "$dest/display_cold.json" --rt-manifest "$dest/rt/manifest.json"
    fi
done
