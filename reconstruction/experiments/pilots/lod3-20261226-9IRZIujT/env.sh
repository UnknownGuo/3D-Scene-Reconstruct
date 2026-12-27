set -euo pipefail
umask 077
export A="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
export P="$(realpath "$A/../..")"
export L="${LOD22:-$P/pilots/lod22-buildings-20261226-oK5insXI/final}"
source "$L/runtime.sh"
cd "$A"
export PATH="$HOME/.nvm/versions/node/v22.23.0/bin:$PATH" PY="$V" BL="$BLENDER"
export OMP_NUM_THREADS=1 PYTHONPATH="$A/src:$PYTHONPATH"
