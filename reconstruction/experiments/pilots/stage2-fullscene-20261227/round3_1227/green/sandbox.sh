#!/usr/bin/env bash
# Isolated facility onboarding only. Source the requested product environment first.
set -euo pipefail
G=$(cd "$(dirname "$0")";pwd -P)
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" TMPDIR="$G" XDG_CACHE_HOME="$G/cache" BLENDER_USER_CONFIG="$G/bl_config" MPLCONFIGDIR="$G/mpl"
cd "$G/../../round2"
"$V" -Bu "$G/clean_assets.py"
"$BL" -b -t 2 --factory-startup --disable-autoexec --python-exit-code 3 -P "$G/mount_sandbox.py"
"$V" -B "$G/test_assets.py"
