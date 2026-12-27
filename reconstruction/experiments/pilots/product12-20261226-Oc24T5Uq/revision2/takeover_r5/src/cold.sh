#!/usr/bin/env bash
set -euo pipefail
source ./env.sh
batch="$P/revision2/takeover_r5"
phase="$1"
[[ "$phase" = stage1 || "$phase" = stage2 ]]
export DRJIT_NUM_THREADS=3 CUDA_VISIBLE_DEVICES=""
unset PYTHONPATH
mkdir -p "$batch/evidence/$phase"
for site in $SITES; do
    folder="$batch/release/extracted/$site/$phase"
    report="$batch/evidence/$phase/$site"
    printf 'COLD %s %s\n' "$phase" "$site"
    (cd "$folder"; nice -n 10 "$RT" -B -I "$P/src/smoke.py" "$report.rt.json")
    export P12_BLENDER_AUDIT="$report.blend.json"
    nice -n 12 "$BL" -b --factory-startup -t 3 --disable-autoexec "$folder/model.blend" --python-exit-code 4 --python "$P/src/reopen.py" -- "$folder"
    cmp <("$V" -m json.tool --sort-keys "$folder/blend_check.json") <("$V" -m json.tool --sort-keys "$P12_BLENDER_AUDIT")
done
