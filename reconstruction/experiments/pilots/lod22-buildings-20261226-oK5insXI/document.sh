#!/bin/bash
# Build only the private reader for the verified six-scene pilot.
set -euo pipefail
umask 077
source_dir="$(cd "$(dirname "$0")" && pwd -P)"
base="${1:-$source_dir}"
base="$(cd "$base" && pwd -P)"
test -s "$base/result.json" && test -s "$base/four.json" && test -d "$base/docs/assets/cases" || { echo "A complete rendered batch is required" >&2; exit 73; }
source "$base/runtime.sh"
doc="$source_dir/publish"
web="${REPORT_PY:-$HOME/venvs/playwright/bin/python}"
mkdir -p checks/reader
export PYTHONPATH="$doc:$PYTHONPATH:$MATSITE"
"$V" "$doc/recheck.py"
"$V" "$doc/viewqa.py" --ensure
"$V" "$doc/viewconfirm.py"
"$V" "$doc/bands.py"
"$V" "$doc/guide.py"
"$web" "$doc/print_check.py"
"$web" "$doc/reader_check.py"
"$V" - <<'PY'
from foundation import *
base=ROOT/'docs'
files={str(f.relative_to(base)):digest(f) for f in base.rglob('*')if f.is_file()}
need(set(k for k in files if '/' not in k)=={'index.html','B045-compare.png','复核与运行.md','建筑精修简报.pdf'},'unexpected top-level public artifact')
need(all(k.endswith(('.html','.md','.png','.jpg','.pdf')) for k in files),'disallowed report payload')
save(ROOT/'checks/reader_files.json',files)
print('PRIVATE_REPORT',base,len(files),flush=True)
PY
