set -euo pipefail
umask 077
export E="$(cd "$(dirname "${BASH_SOURCE[0]}")"&&pwd -P)"
source "$E/../env.sh"
export PIL="$PIPE/pilots"
export G="$W" L="$PIL/lod22-buildings-20261226-oK5insXI" F="$A"
export PYTHONPATH="$E:$E/third:$PYTHONPATH" BLIS_NUM_THREADS=1
export TMPDIR=$E XDG_CACHE_HOME=$E/cache MPLCONFIGDIR=$E/cache NUMBA_CACHE_DIR=$E/cache BLENDER_USER_CONFIG=$E/blconfig
cd "$E"
