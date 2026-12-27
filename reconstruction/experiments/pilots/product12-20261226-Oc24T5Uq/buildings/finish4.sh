set -euo pipefail
source new.sh
"$V" -u collect.py "$@"
bash send4.sh final4 "$@"
