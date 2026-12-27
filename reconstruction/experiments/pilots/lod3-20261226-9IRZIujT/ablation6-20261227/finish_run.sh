#!/bin/bash
set -euo pipefail
source runtime.sh
sha256sum -c reference/reference.sha256
"$PY" -u src/agent.py apply
"$PY" -u src/score.py G3
"$PY" -u src/check_openings.py
"$BLENDER" -b -t 3 --python-exit-code 1 -P src/blend.py -- G3
"$PY" -u src/report.py
