#!/bin/bash
set -euo pipefail
s=$1;b=$2;d=$3
"$V" -u water_guard.py "$s" "$b" "$d"
bash export.sh "$s" "$d"
"$V" -u view.py "$s" "$d"
"$V" -u diagnose.py "$s" "$d"
"$V" -u crop_objects.py "$s" "$d" building vehicle tree water
"$V" -u evidence_tools.py "$s" "$d"
