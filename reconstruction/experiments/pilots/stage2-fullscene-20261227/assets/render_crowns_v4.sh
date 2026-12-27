#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$HOME/data3/3D-Reconstruction"
BASE="$ROOT/pipeline/pilots/product12-20261226-Oc24T5Uq"
BLENDER="$HOME/data3/tools/blender-5.2.2-linux-x64/blender"
mkdir -p figures/v4/before figures/v4/after
export WIDTH=960 SAMPLES=12 SCALE=1.15 LOCAL=40 CUDA_VISIBLE_DEVICES=""
for rank in before after; do
    scene="$BASE/revision2/takeover_r5/release/extracted/b_block/stage2/model.blend"
    if [[ "$rank" == after ]]; then
        scene="$PWD/release_v4/b_block/model.blend"
    fi
    nice -n 10 "$BLENDER" -b --factory-startup -t 4 --disable-autoexec "$scene" \
        --python-exit-code 4 -P "$BASE/src/render.py" -- "figures/v4/$rank" T006+T007+T006_S1+T007_S1
done
