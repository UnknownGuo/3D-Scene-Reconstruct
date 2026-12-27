set -euo pipefail
source new.sh
"$V" -u precision_replay.py product4/lod22 product4/verification2 "$@"
