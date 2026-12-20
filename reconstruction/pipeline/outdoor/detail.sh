#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export X=$PWD P=$(dirname "$PWD")
"$BL" --background --factory-startup --disable-autoexec -t 4 --python-exit-code 1 -P "$X/export_detail.py" -- "$1" "$2"
timeout 140 bash "$X/display_detail.sh" detail_view "$2/Building.blend"
