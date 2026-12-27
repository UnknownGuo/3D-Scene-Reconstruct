#!/bin/bash
set -euo pipefail
"$V" "$X/src/cv_planes.py"
bash "$X/package.sh"
bash "$X/native.sh"
"$V" "$X/src/pixelcheck.py"
"$V" "$X/src/audit.py"
"$V" "$X/src/sections.py"
