#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source ../env.sh
cd "$P/terrain"
dest=${TERRAIN_REPLAY:-$PWD}
[[ "$dest" == "$PWD" || "$dest" == "$PWD/rechecks/run-"* ]] || exit 3
mkdir -p "$dest/work/cache" "$dest/work/home"
export TMPDIR="$dest/work" XDG_CACHE_HOME="$dest/work/cache" MPLCONFIGDIR="$dest/work/cache" DRJIT_THREAD_COUNT=1
HOME="$dest/work/home" "$RT" -u -B - "$dest" <<'PY'
import check_clearance as c
from types import SimpleNamespace as options
from pathlib import Path
import sys
c.dr.set_thread_count(1)
D=Path(sys.argv[1])/'step4h'
args=options(mesh=D/'out',dest=D/'trace',rays=c.P/'work/lines')
for s in ['b_block','a_full']:c.run(s,args)
PY
bash build.sh - <<'PY'
import sight_check as tc
from clearscan import acquire,O
f=acquire()
for s in ['b_block','a_full']:tc.check(s,f,O/'step4h/trace')
PY
