#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
unset SURFACE
set -e
"$V" -B -u cars.py --rescue "$@"
"$V" -B -u - "$@" <<'PY'
from bridge import *
for x in load('bridges.json'):
 if x['site'] in sys.argv[1:]:make(x,OUT)
PY
"$V" -B -u trees.py "$@"
echo READY_FOR_QA
