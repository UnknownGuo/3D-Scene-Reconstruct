#!/usr/bin/env bash
# Build local dependencies from source without distributing binaries or datasets.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
source pipeline/outdoor/runtime.sh
cd "$P"
mkdir -p releases/rc5-dev releases/v5-01
target=releases/rc5-dev/raster.so
tmp=$(mktemp releases/rc5-dev/raster.so.XXXXXXXX)
trap 'rm -f "$tmp"' EXIT
"${CC:-cc}" -std=c11 -O3 -fPIC -shared src/rc5/raster.c -lm -o "$tmp"
if test -e "$target"; then
    if ! cmp -s "$tmp" "$target"; then
        echo "An existing $target differs. Use a fresh checkout to preserve prior runs." >&2
        exit 1
    fi
else
    mv -n "$tmp" "$target"
fi
# This viewport is part of the run signature. Do not regenerate it on a rerun.
template=releases/v5-01/viewport.blend
if ! test -e "$template"; then
    timeout 90 bash src/v5/display.sh template
fi
test -s "$template"
"$BL" -b -t 2 --factory-startup --disable-autoexec "$template" --python-exit-code 1 --python-expr 'import bpy; assert len(bpy.data.workspaces) >= 3'
echo "Ready: $target and $template"
