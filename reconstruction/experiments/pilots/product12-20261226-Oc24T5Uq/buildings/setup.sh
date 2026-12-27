set -euo pipefail
umask 077
export M=$(dirname "$(realpath "$BASH_SOURCE")")
source "$(dirname "$M")/env.sh"
export TMPDIR="$M" XDG_CACHE_HOME="$M/.cache" MPLCONFIGDIR="$M/.mpl"
export TBB_NUM_THREADS=1 MALLOC_ARENA_MAX=2 OPENBLAS_MAIN_FREE=1 NUMBA_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1
export PIDS=$(nice -n 8 python3 -c 'import os;a=sorted(os.sched_getaffinity(0));print(",".join(map(str,a[4:8]if len(a)>=8 else a[:4])))')
export L=$(dirname "$SIX")
export C="$A"
export B=$(dirname "$P")
export T="$ROOT/coarse"
export S="$W/products/phase1/scenes"
export OMP_NUM_THREADS=1
cd "$M"
