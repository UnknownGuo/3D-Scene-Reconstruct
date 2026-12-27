#!/usr/bin/env bash
set -euo pipefail
W=$(cd "$(dirname "$0")" && pwd)
cd "$W/..";source env.sh
q=$(realpath "$1")
[[ "$q" == "$A/jobs/$(basename "$W")/"* && ! -e "$q/delivery.json" ]] || exit 3
exec 8>"$q/.lock"; flock -n 8 || exit 66
echo "$(date -Is) score"
"$PY" -u "$W/score.py" "$q"
for f in assemble check; do
  echo "$(date -Is) $f"
  "$BL" --background --factory-startup --disable-autoexec -t 2 --python-exit-code 7 --python "$A/src/$f.py" -- "$q" > "$q/$f.log" 2>&1 || { tail -16 "$q/$f.log";exit 7; }
done
echo "$(date -Is) preview"
"$PY" -u "$W/preview.py" "$q"
"$PY" -u src/release.py "$q"
echo "$(date -Is) complete"
