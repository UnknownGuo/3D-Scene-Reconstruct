#!/bin/bash
set -euo pipefail
[[ "$PWD" == "$X"/batch/* ]]
"$V" -u "$X/src/join_policy.py"
"$V" -u "$X/src/merge_scene.py"
for entry in batch_blend batch_reopen;do
    "$BLENDER" -b --factory-startup --disable-autoexec -t 4 --python-exit-code 1 -P "$X/src/$entry.py"
done
if [[ -e rt ]]; then prior=$(mktemp -d "$X/checks/previous_export.XXXXXX");mv rt "$prior/";fi
"$V" "$CORE/radio.py"
"$SIONNA_PY" "$CORE/smoke.py" rt
bash "$X/native.sh"
"$V" -u "$X/src/batch_check.py"
