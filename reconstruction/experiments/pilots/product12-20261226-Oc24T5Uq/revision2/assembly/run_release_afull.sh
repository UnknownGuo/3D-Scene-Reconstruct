#!/bin/bash
# a_full re-release after the 2026-12-27 floaters grounding: assemble both stages
# from the welded assembly trees, verify RT/Blender, audit bodies, ledger, bundle,
# and cold-reload the extracted package. The reservoir release stays untouched.
set -o pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1
source ./env.sh
unset P12_BLENDER_AUDIT
RUN=$P/revision2/release_afull
[[ ! -e "$RUN" && ! -L "$RUN" ]] || exit 67; mkdir -p "$RUN" || exit 1
# one-time: bring a_full's lod22 replacements into the assembly extra tree
if [ ! -d revision2/assembly/buildings/lod22/a_full ]; then
  cp -r buildings/final4h/lod22/a_full revision2/assembly/buildings/lod22/a_full
fi
run_bundle() (
 set -e
 local stage=$1
 echo "start a_full stage$stage $(date -Is)"
 nice -n 12 "$V" -u src/assemble.py "$RUN/stage$stage" a_full --stage "$stage" \
   --base revision2/assembly/buildings/base --extra revision2/assembly/buildings/lod22 \
   --objects objects/runs/final4h/out --terrain revision2/terrain/out
 local folder="$RUN/stage$stage/a_full"
 nice -n 9 "$RT" -u src/check_rt.py "$folder/rt" "$folder/rt_check.json"
 nice -n 10 "$BL" -b --factory-startup -t 4 --disable-autoexec --python-exit-code 4 --python "$P/src/blend.py" -- "$folder"
 nice -n 10 "$BL" -b --factory-startup -t 4 --disable-autoexec "$folder/model.blend" --python-exit-code 4 --python "$P/src/reopen.py" -- "$folder"
 echo "complete a_full stage$stage $(date -Is)"
)
run_bundle 1; r1=$?
run_bundle 2; r2=$?
echo "bundles $r1 $r2"
[ "$r1" = 0 ] && [ "$r2" = 0 ] || exit 21
mkdir -p "$RUN/qa"
for n in stage1 stage2; do nice -n 12 "$V" -u src/inspect_bodies.py "$RUN/$n" "$RUN/qa/$n"; done
nice -n 12 "$V" -u src/ledger.py revision2/assembly/buildings/base revision2/assembly/buildings/lod22 "$RUN/qa" --root "$RUN" --sites a_full
nice -n 12 "$V" -u - <<'PY'
import sys
sys.path.insert(0,'src')
from bundle import add
from pathlib import Path
run=Path('revision2/release_afull')
meta=add(run,run/'qa','a_full',run/'packages',run/'extracted')
from core import save
save(run/'packages.json',dict(a_full=meta))
print('BUNDLED',meta['sha256'])
PY
echo "BUNDLE_RC=$?"
export CUDA_VISIBLE_DEVICES="" DRJIT_NUM_THREADS=3
unset PYTHONPATH
d="revision2/release_afull/extracted/a_full"
for m in stage1 stage2; do
  (cd "$d/$m";nice -n 15 "$RT" -B -I "$P/src/smoke.py" "$RUN/qa/standalone_${m}.json") || exit 1
  export P12_BLENDER_AUDIT="$RUN/qa/standalone_blender_${m}.json"
  nice -n 10 "$BL" -b --factory-startup -t 4 --disable-autoexec "$d/$m/model.blend" --python-exit-code 4 --python "$P/src/reopen.py" -- "$d/$m" || exit 1
  "$V" -c "import json,sys; a,b=[json.load(open(x))for x in sys.argv[1:]]; assert a==b" "$d/$m/blend_check.json" "$P12_BLENDER_AUDIT"
done
echo "RELEASE_AFULL_DONE"
