#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh ""
id="$1"
[[ "$id" =~ ^[A-Za-z0-9_-]+$ ]]
export PYTHONHASHSEED=0
export PYTHONPATH="$W/src/third:$PYTHONPATH:$UPSTREAM/outdoor"
read -r site batch < <("$V" -c 'from survey_entry import settings;import sys; a,b,r=settings(sys.argv[1]);assert not (r/"frozen_result.json").exists();print(a["key"],a["run"])' "$id")
root="$W/survey/$site/$batch"
out="$W/products/phase3/$site"
detail="$out/detail/$site"
tool=$(dirname "$CORE")/tools
stage="$W/adapter3/$site"
mkdir -p "$out" "$W/adapter3"
export OMP_NUM_THREADS=2
if [[ "$("$V" -c 'import json,sys;print(json.load(open(sys.argv[1]))["scope"])' "meta/stage3/$id.json")" == unseen ]];then
 "$V" -c 'import sys;from preregister import check_code;check_code(sys.argv[1])' "$id"
fi
function measure_step() {
 local label="$1"
 shift
 echo "$label start $(date -u)"
 /usr/bin/time -v "$@" >"$W/logs/$id-$label.log" 2>&1
 echo "$label OK $(date -u)"
}
for next in "$@";do
 case "$next" in
 "$id") continue;;
 export)
 measure_step frame "$V" -c 'from frame_scene import choose;from pathlib import Path;import sys;choose(Path(sys.argv[1]))' "$root"
 for mode in export_scene check_scene;do
  measure_step "$mode" "$BLENDER" -b --factory-startup --disable-autoexec -t 2 --python-exit-code 1 -P "$W/src/third/$mode.py" -- "$site" "$batch"
 done;;
 adapt)
 measure_step adapt "$V" -u "$tool/outdoor.py" "$UPSTREAM" "$root" "$stage" --id "$site";;
 coarse)
 measure_step coarse "$V" -u "$tool/run.py" --jobs 1 --mode blender --lock "$stage/outdoor.lock.json" --out "$out/coarse";;
 bind)
 mkdir -p "$detail";cd "$detail"
 measure_step bind "$V" -u "$W/src/third/bind_raw.py" "$id";;
 transfer)
 cd "$detail"
 measure_step transfer "$V" -u "$B/src/transfer.py";;
 refine|boundary|layout|geometry_check)
 cd "$detail"
 measure_step "$next" "$V" -u "$W/src/third/$next.py";;
 native)
 cd "$detail"
 measure_step native_build "$BLENDER" -b --factory-startup --disable-autoexec -t 2 "$out/coarse/$site/model.blend" --python-exit-code 1 -P "$W/src/native_tool.py" -- build
 measure_step native_read "$BLENDER" -b --factory-startup --disable-autoexec -t 2 "$detail/development.blend" --python-exit-code 1 -P "$W/src/native_tool.py" -- read;;
 *) echo "Unknown step $next";exit 2;;
 esac
done
