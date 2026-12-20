#!/usr/bin/env bash
# The outdoor and V5 suites use generated scenes. RC5 and V5p also need local baselines.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
source pipeline/outdoor/runtime.sh
case "${1:-}" in ""|--with-baselines) ;; *) echo "Usage: bash check.sh [--with-baselines]" >&2; exit 2;; esac
cd "$P"
if ! test -s releases/v5-01/viewport.blend || ! test -s releases/rc5-dev/raster.so; then
    echo "Run bash prepare.sh from reconstruction/ first." >&2
    exit 1
fi
"$V" - <<'PY'
from pathlib import Path
import subprocess
folders=[Path("outdoor"), Path("src"), Path("tests")]
py=[p for d in folders for p in d.rglob("*.py") if not set(p.parts)&{"jobs","models","native"}]
sh=[p for d in folders for p in d.rglob("*.sh") if not set(p.parts)&{"jobs","models","native"}]
for path in py:
    compile(path.read_bytes(), str(path), "exec")
for path in sh+[Path("../prepare.sh"),Path("../check.sh"),Path("../check_assets.sh")]:
    subprocess.run(["bash","-n",path],check=True)
print(f"Checked syntax of {len(py)} Python files and {len(sh)+3} shell scripts")
PY
(cd outdoor && "$V" -m unittest discover -v -s .)
"$V" -m unittest discover -v -s tests/v5
if [[ ${1:-} == --with-baselines ]]; then
    PYTHONPATH="$P/src/rc5:$P/src" "$V" -m unittest discover -v -s tests/rc5
    "$V" -m unittest discover -v -s tests/v5p
fi
