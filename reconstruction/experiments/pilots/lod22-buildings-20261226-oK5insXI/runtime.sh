#!/bin/bash
set -euo pipefail
umask 077
export X="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
export P="${UPSTREAM:-$HOME/data3/3D-Reconstruction/pipeline}"
export CO="${CO:-$P/pilots/coarse-outdoor-20261225-gEaSY6sO}"
export CA="${CA:-$P/pilots/coarse-auto-20261225-4RKufHUW}"
export V="${V:-$P/../coarse/.venv/bin/python}" UPSTREAM="$P"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
cd "$X"
source "$X/env.sh"
