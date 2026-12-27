#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
source upgrade/setup.sh
id="$1"
site=$("$V" -c 'from survey_entry import settings;import sys; a,d,p=settings(sys.argv[1]);print(a["key"])' "$id")
export PYTHONPATH="$U/src:$W/src/third:$PYTHONPATH"
out="$W/products/phase3/$site"
cd "$out/detail/$site"
test ! -f "$W/survey/$site/v1/frozen_result.json"
if [[ "$id" != known ]]; then
 "$V" -c 'import sys; from preregister import check_code;check_code(sys.argv[1])' "$id"
fi
"$V" -u "$U/src/fresh.py" refine
"$V" -u "$U/src/fresh.py" layout
for step in build read;do
 scene="$out/coarse/$site/model.blend"
 if [[ "$step" == read ]];then scene="$PWD/development.blend";fi
 "$BLENDER" -b --factory-startup --disable-autoexec -t 2 "$scene" --python-exit-code 1 -P "$W/src/native_tool.py" -- "$step"
done
