#!/usr/bin/env bash
# Source this file to use the checks from a shell, or use run_outdoor.sh directly.
X=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
P=$(dirname "$X")
U=${RECON_UAV_DIR:-"$(dirname "$P")/public_uav"}
V=${RECON_PYTHON:-"$(command -v python3)"}
GP=${RECON_SEG_PYTHON:-"$V"}
BL=${RECON_BLENDER:-"$(command -v blender || printf blender)"}
COL=${RECON_COLMAP:-"$(command -v colmap || printf colmap)"}
export X P U V GP BL COL
export RECON_PYTHON="$V" RECON_SEG_PYTHON="$GP" RECON_BLENDER="$BL" RECON_COLMAP="$COL"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$X:$P/src/v5p:$P/src/v5:$P/src/rc5:$P/src"
