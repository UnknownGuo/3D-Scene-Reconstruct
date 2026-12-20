#!/bin/bash
set -euo pipefail
cd "$X"
s=$1
r=$2
d=$3
"$V" -u structure_pass.py "$s" "$r" "$d"
if test -L "jobs/$s/$d/assembly";then exit 0;fi
bash export.sh "$s" "$d"
"$V" -u view.py "$s" "$d"
"$V" -u diagnose.py "$s" "$d"
"$V" -u crop_objects.py "$s" "$d" building vehicle tree water
"$V" -u evidence_tools.py "$s" "$d"
