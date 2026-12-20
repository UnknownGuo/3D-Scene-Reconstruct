#!/usr/bin/env bash
# Reuse the submitted training cameras and the unchanged scene methods; stop at scene export.
set -euo pipefail
cd "$X"
site=$1
previous=$2
terrain=$3
structure=$4
for part in "$site" "$previous" "$terrain" "$structure";do
  [[ $part =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,62}$ ]] || exit 32
done
test "$previous" != "$terrain" && test "$terrain" != "$structure" && test "$previous" != "$structure" || exit 33
base="jobs/$site"
test -s "$base/$previous/assembly/qa.json" && test -s "$base/$previous/assembly/Scene.ui.json" || exit 34
test ! -e "$base/$terrain" && test ! -e "$base/$structure" || exit 35
check_model(){
  local batch=$1
  "$V" -u view.py "$site" "$batch"
  "$V" -u diagnose.py "$site" "$batch"
  if test -s "$base/$previous/diagnostics/gaps.json";then
    "$V" -u diagnose_gaps.py "$site" "$previous" "$batch"
  fi
}
check_model "$previous"
"$V" -u water_guard.py "$site" "$previous" "$terrain"
bash export.sh "$site" "$terrain"
check_model "$terrain"
"$V" -u structure_pass.py "$site" "$terrain" "$structure"
if ! test -L "$base/$structure/assembly";then
  bash export.sh "$site" "$structure"
  check_model "$structure"
fi
for stage in "$previous" "$terrain" "$structure";do
  test -f "$base/$stage/assembly/Scene.blend" && test -f "$base/$stage/assembly/Scene.ui.json"
  test -s "$base/$stage/diagnostics/health.json"
done
echo "Final coarse assembly"
realpath "$base/$structure/assembly/Scene.blend"
