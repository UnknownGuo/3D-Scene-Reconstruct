set -euo pipefail
umask 077
export P=$(cd "$(dirname "${BASH_SOURCE[0]}")";pwd -P)
export PIPE=$(realpath "$P/../..")
export ROOT=$(realpath "$PIPE/..")
export V="$ROOT/coarse/.venv/bin/python" RT="$HOME/data/rt_venvs/sionna_rt22/bin/python" BL="$HOME/data3/tools/blender-5.2.2-linux-x64/blender"
export SIX="$PIPE/pilots/lod22-buildings-20261226-oK5insXI/final/batch" M44="$PIPE/pilots/assembly-m44-20261225-99eypGMe" W="$PIPE/pilots/geometry-audit-20261226-cwGkYpb8" A="$ROOT/coarse/v3/closure"
export SITES="b_block village_farm reservoir a_full plymouth industrial vineyard"
export PYTHONPATH="$P/src:$P/lib" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 MPLBACKEND=Agg MPLCONFIGDIR="$P/work/mpl" CUDA_VISIBLE_DEVICES="" LC_ALL=C.UTF-8
export BLENDER_USER_CONFIG="$P/work/blender-config"
