#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
source upgrade/setup.sh
test ! -d survey/karlsruhe100
test ! -e meta/stage3/public.lock.json
test -f survey/control_raw/v1/evaluation/result.json
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
"$V" "$W/src/third/preregister.py" public
bash bin/prep3.sh public
bash bin/model3.sh public export adapt coarse bind transfer
bash upgrade/fresh.sh public
"$V" "$U/src/seal.py" public
"$V" "$U/src/validate.py" public
