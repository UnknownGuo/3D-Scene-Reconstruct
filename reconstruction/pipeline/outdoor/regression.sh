#!/bin/bash
set -euo pipefail
cd "$X"
bash test_suite.sh
"$V" -m unittest -v test_guards test_pairing test_reference test_competition test_retry test_integration test_guided test_scene_ui test_surveys test_sections test_tiled test_photo_grid test_recovery test_ring
"$V" - <<'PY'
from pathlib import Path
import subprocess
paths=list(Path().glob('*.py'));shells=list(Path().glob('*.sh'))
for p in paths:compile(p.read_bytes(),str(p),'exec')
for p in shells:subprocess.run(['bash','-n',p],check=True)
print('Python syntax',len(paths),'Shell syntax',len(shells))
PY
