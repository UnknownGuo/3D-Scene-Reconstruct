#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
dest="$1";review="$2";shift 2
source env.sh
sites=(industrial vineyard plymouth village_farm b_block reservoir)
if (( $# > 0 ));then sites=("$@");fi
for site in "${sites[@]}";do (
 dir="$dest/$site";mkdir -p "$dir"
 args=("$site" "$dir" "$review")
 if [[ -n "${SECOND:-}" ]];then args+=("$SECOND");fi
 "$V" "$W/src/layout_model.py" prepare "${args[@]}"
 cd "$dir"
 src=$("$V" -c "import json;print(json.load(open('layout.json'))['parent'])")
 "$BLENDER" -b --factory-startup --disable-autoexec -t 2 "$src" --python-exit-code 1 -P "$W/src/native_tool.py" -- build
 "$BLENDER" -b --factory-startup --disable-autoexec -t 2 "$dir/development.blend" --python-exit-code 1 -P "$W/src/native_tool.py" -- read
 "$V" "$W/src/layout_model.py" check "${args[@]}"
); done
