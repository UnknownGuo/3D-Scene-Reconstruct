#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
umask 077
source outdoor/runtime.sh
export R=$P/releases/v5-01 Q=$P/releases/v5-01p
export PYTHONPATH=$P/src/v5p:$P/src/v5:$P/src/rc5 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec >"$Q/$1.log" 2>&1
date
trap 'echo rc=$?;date' EXIT
bash -ec "$2"
