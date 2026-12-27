set -euo pipefail
cd "$(dirname "$0")"
site='village_farm reservoir industrial vineyard plymouth'
bash build.sh ledger.py clear4h final4h $site
bash build.sh preserve_probe.py $site
RAY_AUDIT=clear4h bash build.sh residuals.py
bash build.sh receiver.py $site
