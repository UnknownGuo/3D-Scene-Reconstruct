#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/runtime.sh"
site=$1
mkdir -p runs
case "$site" in hall|tower|home|village) ;; *)exit 61 ;; esac
mkdir "$X/runs/$site"
source "$X/case.sh" "$site"
cp "$X/config/${site}_display.json" display.json
"$V" "$X/src/bind.py" "$X/config/$site.json"
"$V" "$X/src/views.py"
if [[ "$site" == hall ]];then
    "$V" "$X/src/cv_hall.py"
else
    "$V" "$X/src/cv_planes.py"
    "$V" "$X/src/perimeter.py"
    "$V" "$X/src/footprints.py"
    "$V" "$X/src/hypothesis.py"
fi
bash "$X/package.sh"
bash "$X/native.sh"
"$V" "$X/src/pixelcheck.py"
"$V" "$X/src/audit.py"
"$V" "$X/src/sections.py"
"$V" "$X/src/coverage.py"
if [[ "$site" == hall ]];then
    "$V" "$X/src/gate_hall.py"
else
    "$V" "$X/src/decision.py"
fi
if [[ "${RENDER:-1}" == 1 ]];then
    "$BLENDER" -b --factory-startup --disable-autoexec -t 4 --python-exit-code 1 -P "$X/src/render.py"
fi
