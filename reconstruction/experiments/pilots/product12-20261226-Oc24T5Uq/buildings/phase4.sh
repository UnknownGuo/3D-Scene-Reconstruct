set -euo pipefail
source new.sh
for site in "$@"; do
    test -s "$M/product4/base/$site/ready.json"
    "$V" -u trials.py rerun4 "$site"
done
