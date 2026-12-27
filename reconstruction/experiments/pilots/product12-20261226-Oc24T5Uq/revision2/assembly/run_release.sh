#!/bin/bash
set -o pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1
source ./env.sh
unset P12_BLENDER_AUDIT
RUN=$P/revision2/release
[[ ! -e "$RUN" && ! -L "$RUN" ]] || exit 67; mkdir -p "$RUN" || exit 1
run_bundle() (
 set -e
 local stage=$1
 echo "start reservoir stage$stage $(date -Is)"
 nice -n 12 "$V" -u src/assemble.py "$RUN/stage$stage" reservoir --stage "$stage" \
   --base revision2/assembly/buildings/base --extra revision2/assembly/buildings/lod22 \
   --objects revision2/assembly/objects/out --terrain revision2/terrain/out
 local folder="$RUN/stage$stage/reservoir"
 nice -n 9 "$RT" -u src/check_rt.py "$folder/rt" "$folder/rt_check.json"
 nice -n 10 "$BL" -b --factory-startup -t 4 --disable-autoexec --python-exit-code 4 --python "$P/src/blend.py" -- "$folder"
 nice -n 10 "$BL" -b --factory-startup -t 4 --disable-autoexec "$folder/model.blend" --python-exit-code 4 --python "$P/src/reopen.py" -- "$folder"
 echo "complete reservoir stage$stage $(date -Is)"
)
run_bundle 1; r1=$?
run_bundle 2; r2=$?
echo "bundles $r1 $r2"
mkdir -p "$RUN/qa"
for n in stage1 stage2; do nice -n 12 "$V" -u src/inspect_bodies.py "$RUN/$n" "$RUN/qa/$n"; done
nice -n 12 "$V" -u src/ledger.py revision2/assembly/buildings/base revision2/assembly/buildings/lod22 "$RUN/qa" --root "$RUN" --sites reservoir
export DRJIT_NUM_THREADS=4 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES="" PYTHONPATH="$P/src"
nice -n 15 "$RT" -u src/audit_ground.py "$RUN/stage1" "$RUN/qa/cpu"
nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && echo GPU_BUSY && exit 90
export CUDA_VISIBLE_DEVICES=0 P12_RT_BACKEND=cuda_ad_mono_polarized
nice -n 12 "$RT" -u src/audit_ground.py "$RUN/stage1" "$RUN/qa/gpu_ground"
export CUDA_VISIBLE_DEVICES=""
unset P12_RT_BACKEND
nice -n 12 "$V" -u - <<'PY'
import sys
sys.path.insert(0,'src')
from bundle import add
from pathlib import Path
run=Path('revision2/release')
meta=add(run,run/'qa','reservoir',run/'packages',run/'extracted')
from core import save
save(run/'packages.json',dict(reservoir=meta))
print('BUNDLED',meta['sha256'])
PY
echo "BUNDLE_RC=$?"
# cold independent reload of the extracted archive
export CUDA_VISIBLE_DEVICES="" DRJIT_NUM_THREADS=3
unset PYTHONPATH
d="revision2/release/extracted/reservoir"
for m in stage1 stage2; do
  (cd "$d/$m";nice -n 15 "$RT" -B -I "$P/src/smoke.py" "$RUN/qa/standalone_${m}.json") || exit 1
  export P12_BLENDER_AUDIT="$RUN/qa/standalone_blender_${m}.json"
  nice -n 10 "$BL" -b --factory-startup -t 4 --disable-autoexec "$d/$m/model.blend" --python-exit-code 4 --python "$P/src/reopen.py" -- "$d/$m" || exit 1
  "$V" -c "import json,sys; a,b=[json.load(open(x))for x in sys.argv[1:]]; assert a==b" "$d/$m/blend_check.json" "$P12_BLENDER_AUDIT"
done
echo "RELEASE_DONE"
