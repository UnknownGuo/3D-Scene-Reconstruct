# shellcheck shell=bash
export C="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export W="$(dirname "$C")" WEB="$(dirname "$C")/website/roadmap-v1"
export VENV="${VIRTUAL_ENV:-$C/.venv}" PYTHONNOUSERSITE=1
export PATH="$VENV/bin:$HOME/.local/bin:$PATH"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_MAX_THREADS=3 PYTHONPATH="$C/src"
cd "$C" || return 2
