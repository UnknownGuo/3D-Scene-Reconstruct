#!/bin/bash
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1
source ./env.sh
RUN=$P/revision2/release
for out in "$RUN/packages" "$RUN/extracted"; do [[ ! -e "$out" && ! -L "$out" ]] || exit 67; done
mkdir -p "$RUN/packages" "$RUN/extracted"
echo "STEP bundle $(date -Is)"
nice -n 12 "$V" -u - <<'PY' || exit 16
import sys
sys.path.insert(0,'src')
from bundle import add
from core import save
from pathlib import Path
run=Path('revision2/release')
meta=add(run,run/'qa','reservoir',run/'packages',run/'extracted')
save(run/'packages.json',dict(reservoir=meta))
print('BUNDLED',meta['sha256'],meta['files'],meta['bytes'])
PY
echo "STEP cold reload $(date -Is)"
export CUDA_VISIBLE_DEVICES="" DRJIT_NUM_THREADS=3
unset PYTHONPATH
d="revision2/release/extracted/reservoir"
for m in stage1 stage2; do
  (cd "$d/$m";nice -n 15 "$RT" -B -I "$P/src/smoke.py" "$RUN/qa/standalone_${m}.json") || exit 21
  export P12_BLENDER_AUDIT="$RUN/qa/standalone_blender_${m}.json"
  nice -n 10 "$BL" -b --factory-startup -t 4 --disable-autoexec "$d/$m/model.blend" --python-exit-code 4 --python "$P/src/reopen.py" -- "$d/$m" || exit 31
  "$V" -c "import json,sys; a,b=[json.load(open(x))for x in sys.argv[1:]]; assert a==b" "$d/$m/blend_check.json" "$P12_BLENDER_AUDIT" || exit 41
  echo "COLD_OK $m"
done
echo "RELEASE_DONE $(date -Is)"
