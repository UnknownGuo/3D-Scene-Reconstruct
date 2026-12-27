#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
q=$(realpath "$1")
[[ "$q" == "$A"/jobs/* || "$q" == "$A"/runs/* ]] || exit 3
"$PY" -u src/measure_refined.py "$q"
for f in assemble check render3; do
  "$BL" --background --factory-startup --disable-autoexec -t 3 --python-exit-code 7 --python "$A/src/$f.py" -- "$q" > "$q/$f.log" 2>&1 || { tail -20 "$q/$f.log";exit 7; }
done
"$PY" -u src/release.py "$q"
