#!/usr/bin/env bash
set -euo pipefail
source ./env.sh
export DRJIT_NUM_THREADS=3 CUDA_VISIBLE_DEVICES=""
batch="$P/revision2/takeover_r5"
phase="$1"
[[ "$phase" = stage1 || "$phase" = stage2 ]]
run="$batch/replay/$phase"
mkdir -p "$run"
for site in $SITES; do
    args=()
    if [[ "$site" = reservoir ]]; then
        args=(--base revision2/assembly/buildings/base --extra revision2/assembly/buildings/lod22 --objects revision2/assembly/objects/out --terrain revision2/terrain/out)
    else
        args=(--base buildings/final4h/base --extra buildings/final4h/lod22 --objects objects/runs/final4h/out --terrain terrain/final4h/out)
        if [[ "$site" = a_full ]]; then
            args=(--base revision2/assembly/buildings/base --extra revision2/assembly/buildings/lod22 --objects objects/runs/final4h/out --terrain terrain/final4h/out)
        fi
    fi
    export P12_TRACE_ROOT="$batch/replay/trace/$phase/$site"
    candidate="$run/$site"
    frozen="$batch/release/extracted/$site/$phase"
    if [[ ! -f "$candidate/blend_check.json" ]]; then
        nice -n 12 "$V" -u src/assemble.py "$run" "$site" --stage "${phase#stage}" "${args[@]}"
        nice -n 10 "$RT" -u src/check_rt.py "$candidate/rt" "$candidate/rt_check.json"
        nice -n 10 "$BL" -b --factory-startup -t 3 --disable-autoexec --python-exit-code 4 --python "$P/src/blend.py" -- "$candidate"
        nice -n 10 "$BL" -b --factory-startup -t 3 --disable-autoexec "$candidate/model.blend" --python-exit-code 4 --python "$P/src/reopen.py" -- "$candidate"
    fi
    "$V" "$batch/src/replay_compare.py" "$frozen" "$candidate" "$batch/evidence/$phase/$site.replay.json"

done
