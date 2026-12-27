set -euo pipefail
umask 077
export Q="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
export R="${Q%/pipeline/*}"
export P12="$R/pipeline/pilots/product12-20261226-Oc24T5Uq"
source "$P12/env.sh"
export PYTHONPATH="$Q/src:$PYTHONPATH" MPLCONFIGDIR="$Q/logs/mpl" BLENDER_USER_CONFIG="$Q/logs/blender"
export PATH="$HOME/.nvm/versions/node/v22.23.0/bin:$PATH"
export PY="$V" BLENDER="$BL"
cd "$Q"
