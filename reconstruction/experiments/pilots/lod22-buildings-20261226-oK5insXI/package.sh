#!/bin/bash
set -euo pipefail
"$V" "$X/src/product.py"
"$BLENDER" -b --factory-startup --disable-autoexec -t 4 --python-exit-code 1 -P "$X/src/blend.py"
"$BLENDER" -b --factory-startup --disable-autoexec -t 4 --python-exit-code 1 -P "$X/src/reopen.py"
"$V" "$CORE/radio.py"
"$SIONNA_PY" "$CORE/smoke.py" rt
