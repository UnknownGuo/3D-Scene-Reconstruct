set -euo pipefail
source "$(dirname "$(realpath "$0")")/setup.sh"
export P12_TERRAIN=border4g/out
export P12_BASE=raw4
python_cmd=("$V" -u)
if [ ! -f raw4/report.json ]; then "${python_cmd[@]}" ground.py raw4 border4g/out; fi
"${python_cmd[@]}" seam.py trimmed4
if [ ! -f seated4/base/vineyard/ready.json ]; then "${python_cmd[@]}" seat.py trimmed4 seated4; fi
"${python_cmd[@]}" product4base.py product4 seated4
"${python_cmd[@]}" checks1.py product4
