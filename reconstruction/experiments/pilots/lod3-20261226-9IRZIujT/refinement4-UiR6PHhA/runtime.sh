#!/usr/bin/env bash
set -euo pipefail
export V4="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
source "$V4/../env.sh"
cd "$V4"
export W="$A/wide-qaHhQGoR"
export PYTHONPATH="$V4/src:$PYTHONPATH" PATH="$V4/bin:$PATH" PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
