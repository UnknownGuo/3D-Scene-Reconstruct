#!/bin/bash
set -euo pipefail
"$V" "$X/src/hypothesis.py"
bash "$X/package.sh"
bash "$X/native.sh"
"$V" "$X/src/pixelcheck.py"
"$V" "$X/src/audit.py"
"$V" "$X/src/sections.py"
