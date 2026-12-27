#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."; export RR="$PWD"
source "$RR/../../product12-20261226-Oc24T5Uq/env.sh"
export PYTHONPATH="$RR/src:$RR/../terrain:$RR/../buildings:$RR/../assets:$PYTHONPATH" MPLCONFIGDIR="$RR/checks/mpl" BLENDER_USER_CONFIG="$RR/checks/bl_config" DRJIT_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
lock=$1; site=$2; out=$3; export SCENE="$out/$site" CASE="$out/$site/rt"
case "$site" in *[!a-zA-Z0-9_-]*|'') exit 34;;esac
[[ "$RR" == "$PWD" ]]
"$V" -u src/lock.py prepare "$lock/$site" "$SCENE"
"$V" checks/test_rt.py
"$RT" -u "$P/src/check_rt.py" "$CASE" "$SCENE/rt_check.json"
"$RT" -u "$P/src/check_rt.py" "$SCENE/welded/rt" "$SCENE/welded/rt_check.json"
"$V" -u src/contact.py "$CASE" "$SCENE"
"$BL" -b --factory-startup -t 2 --disable-autoexec "../candidate_v2/$site/model.blend" --python-exit-code 4 -P review/display4.py -- "$out/$site"
"$BL" -b --factory-startup -t 2 --disable-autoexec "$out/$site/model.blend" --python-exit-code 4 -P src/cold.py 2>&1 | tee "$SCENE/blender-open.log"
"$V" src/openlog.py "$SCENE"
SCENE="$out/$site" "$V" checks/test_blender.py
"$V" -u src/seal.py "$SCENE"
rc=0
for test in test_seal test_export_contact test_review; do if ! "$V" checks/$test.py;then rc=1;fi; done
exit "$rc"