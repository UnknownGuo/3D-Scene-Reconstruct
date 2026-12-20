#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
root=$1
src=$2
dest=$3
"$BL" --background --factory-startup --disable-autoexec -t 4 --python-exit-code 1 -P "$X/context_asset.py" -- "$root" "$src" "$dest"
timeout 240 bash "$P/src/v5/display.sh" review "$dest/Context.blend"
