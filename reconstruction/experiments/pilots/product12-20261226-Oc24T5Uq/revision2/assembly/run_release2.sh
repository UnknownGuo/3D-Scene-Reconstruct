#!/bin/bash
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1
source ./env.sh
unset P12_BLENDER_AUDIT
RUN=$P/revision2/release
mkdir -p "$RUN/qa"
echo "STEP inspect stage1 $(date -Is)"
nice -n 12 "$V" -u src/inspect_bodies.py "$RUN/stage1" "$RUN/qa/stage1" || exit 11
echo "STEP inspect stage2 $(date -Is)"
nice -n 12 "$V" -u src/inspect_bodies.py "$RUN/stage2" "$RUN/qa/stage2" || exit 12
echo "STEP ledger $(date -Is)"
nice -n 12 "$V" -u src/ledger.py revision2/assembly/buildings/base revision2/assembly/buildings/lod22 "$RUN/qa" --root "$RUN" --sites reservoir || exit 13
echo "STEP ground cpu $(date -Is)"
export DRJIT_NUM_THREADS=4 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES="" PYTHONPATH="$P/src"
nice -n 15 "$RT" -u src/audit_ground.py "$RUN/stage1" "$RUN/qa/cpu" reservoir || true
echo "STEP ground gpu $(date -Is)"
nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && echo GPU_BUSY && exit 90
export CUDA_VISIBLE_DEVICES=0 P12_RT_BACKEND=cuda_ad_mono_polarized
nice -n 12 "$RT" -u src/audit_ground.py "$RUN/stage1" "$RUN/qa/gpu_ground" reservoir || true
export CUDA_VISIBLE_DEVICES=""; unset P12_RT_BACKEND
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
  (cd "$d/$m";nice -n 15 "$RT" -B -I "$P/src/smoke.py" "$RUN/qa/standalone_${m}.json") || exit 2$m
  export P12_BLENDER_AUDIT="$RUN/qa/standalone_blender_${m}.json"
  nice -n 10 "$BL" -b --factory-startup -t 4 --disable-autoexec "$d/$m/model.blend" --python-exit-code 4 --python "$P/src/reopen.py" -- "$d/$m" || exit 3$m
  "$V" -c "import json,sys; a,b=[json.load(open(x))for x in sys.argv[1:]]; assert a==b" "$d/$m/blend_check.json" "$P12_BLENDER_AUDIT" || exit 4$m
  echo "COLD_OK $m"
done
echo "RELEASE_DONE $(date -Is)"
