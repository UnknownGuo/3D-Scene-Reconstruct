#!/usr/bin/env bash
set -euo pipefail
root="$HOME/data3/3D-Reconstruction/pipeline/pilots/product12-20261226-Oc24T5Uq"
source "$root/env.sh"
unset PYTHONPATH
work="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
mkdir -p "$work/img"
for site in reservoir vineyard; do
    if [[ "$site" == reservoir ]]; then crop=(133 120 -5 43); else crop=(58 67 1.5 36); fi
    for label in before after; do
        if [[ "$label" == before ]]; then folder="$root/revision2/takeover_r5/release/extracted/$site/stage2"; else folder="$work/release/$site"; fi
        nice -n 10 "$BL" --background --factory-startup -t 4 --disable-autoexec "$folder/model.blend" \
          --python-exit-code 4 --python "$work/render_crop.py" -- "$work/img/$site-$label.png" "${crop[@]}"
    done
done
