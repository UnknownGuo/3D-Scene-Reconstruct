#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh ""
source "$HOME/data3/tools/colmap/env.sh"
export P="$UPSTREAM" X="$UPSTREAM/outdoor" U="$(realpath "$UPSTREAM/../public_uav")" GP="$HOME/data/rt_venvs/gt_seg/bin/python" BL="$BLENDER" COL="$HOME/data3/tools/colmap/bin/colmap"
export PYTHONPATH="$W/src/third:$X:$P/src/v5p:$P/src/v5:$P/src/rc5:$P/src"
export CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
case "$1" in
known) "$V" -u "$W/src/third/known.py";;
sparse|dense|grid|inspect|photogrammetry|objects|inventory) "$V" -u "$W/src/third/survey_entry.py" "$@";;
semantic) "$GP" -u "$W/src/third/survey_entry.py" "$@";;
*) echo bad_action; exit 2;;
esac
