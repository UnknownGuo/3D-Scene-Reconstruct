#!/usr/bin/env bash
source env.sh
(cd freeze/v3.1;sha256sum --quiet -c ../core-v3.1.sha256)
sha256sum --quiet -c freeze/delivery.sha256
for q in "$A"/jobs/v3/*/*;do
 k=$(basename "$(dirname "$q")")/$(basename "$q")
 o="$A/audit/original/$k";d="$A/audit/replay/$k"
 mkdir -p "$o" "$d"
 if [[ ! -f "$o/delivery.json" ]];then cp "$q"/{review_sources.json,delivery.json,metrics.json,assembly.json} "$o/";fi
 cp "$q"/{fit3.json,source.json,surface.npz} "$d/"
 "$PY" src/measure_refined.py "$d"
 for f in metrics.json assembly.json photo.jpg overlay.png;do cmp "$d/$f" "$q/$f";done
 "$PY" - "$d" "$o" <<'PY'
from pathlib import Path
import sys,json
p,o=map(Path,sys.argv[1:])
l=lambda p:json.loads(p.read_text())
assert l(p/'fit_depth_sources.json')|l(p/'review_sources.json')==l(o/'review_sources.json')
PY
 cp "$d"/{fit_depth_sources.json,review_sources.json} "$q/"
 "$PY" src/release.py "$q"
done
"$PY" -m unittest discover -s tests -v > logs/regression 2>&1
echo COMPLETE
