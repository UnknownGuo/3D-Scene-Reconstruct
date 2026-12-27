set -euo pipefail
source new.sh
"$V" -u reaudit.py product4/lod22 product4/verification "$@"
