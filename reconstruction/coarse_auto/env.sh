# Linux runtime. All data and executables are supplied locally.
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
export ROOT
export UPSTREAM=${UPSTREAM:-${RECON_UPSTREAM:-"$ROOT/../pipeline"}}
export PY=${PY:-${RECON_PYTHON:-$(command -v python3 || printf python3)}}
export BLENDER=${BLENDER:-${RECON_BLENDER:-$(command -v blender || printf blender)}}
export SIONNA_PY=${SIONNA_PY:-${RECON_SIONNA_PYTHON:-"$PY"}}
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH PYTHONOPTIMIZE
export LC_ALL=C.UTF-8
umask 077
