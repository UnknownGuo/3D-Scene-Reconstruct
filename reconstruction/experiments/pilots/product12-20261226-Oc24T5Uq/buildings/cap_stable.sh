set -eu
source new.sh
export P12_TERRAIN=final4h/out P12_BASE=final4h
"$V" -u cap_stable.py "$@"
