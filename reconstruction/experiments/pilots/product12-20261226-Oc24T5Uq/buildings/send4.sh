set -euo pipefail
source new.sh
src="$1"
shift
for s in "$@";do
   test -s "$M/$src/reviews/$s/ready.json"
   "$V" -u promote.py "$src" product4/lod22 "$s"
done
