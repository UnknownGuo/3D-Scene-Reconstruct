set -euo pipefail
source new.sh
export P12_TERRAIN=final4h/out P12_BASE=final4h
"$V" -u ray_cap.py "$@"
