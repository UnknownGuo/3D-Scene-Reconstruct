#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
s=$1
batch=$2
"$V" -u frame_scene.py "$s" "$batch"
for mode in export_scene check_scene;do
 "$BL" --background --factory-startup --disable-autoexec -t 4 --python-exit-code 1 -P "$X/$mode.py" -- "$s" "$batch"
done
timeout 210 bash "$P/src/v5/display.sh" review "$X/jobs/$s/$batch/assembly/Scene.blend"
