set -euo pipefail
source "${COLMAP_ENV:?set COLMAP_ENV to the local environment script}"
export CUDA_VISIBLE_DEVICES=0
cd "$RR"
RAW="$1" "$V" checks/test_raw.py
export PYTHONPATH="$PIPE/outdoor:$PYTHONPATH"
nice -n 12 "$V" -u -c 'from dense import *;root=Path(sys.argv[1]).resolve();src=load(root/"source.json");spec=load(X/"jobs"/src["key"]/"first/dense_plan.json");require(sha(COL)==spec["binary"],"COLMAP changed");run(root,spec["dim"],spec["numsrc"],spec["iterations"],spec["samples"])' "$1"
