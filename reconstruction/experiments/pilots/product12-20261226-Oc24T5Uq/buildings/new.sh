set -euo pipefail
source "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/setup.sh"
export P12_TERRAIN=border4g/out P12_BASE=product4 P12_LOWER=seated4 P12_RULES=stage4
