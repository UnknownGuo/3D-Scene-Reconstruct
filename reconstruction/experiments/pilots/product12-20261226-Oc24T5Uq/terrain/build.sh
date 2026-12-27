#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source ../env.sh
export O="$P/terrain"
cd "$O"
mkdir -p qa work work/mpl work/cache logs out
export TMPDIR="$O/work" MPLCONFIGDIR="$O/work/mpl" XDG_CACHE_HOME="$O/work/cache" PYTHONPATH="$O:$PYTHONPATH" OPENCV_OPENCL_RUNTIME=disabled GDAL_NUM_THREADS=1 PROJ_NETWORK=OFF NUMBA_NUM_THREADS=1
exec "$V" -B -u "$@"
