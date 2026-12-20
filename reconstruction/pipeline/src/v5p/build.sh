#!/bin/bash
set -euo pipefail
umask 077
if [ "$#" = 0 ];then set -- b_block village_farm reservoir;fi
for s in "$@";do case "$s" in b_block|village_farm|reservoir) ;; *) exit 2;;esac;done
"$V" src/v5p/mesh_v5p.py "$@"
"$V" src/v5p/camera.py "$@"
for op in pack verify;do
 "$BL" -b -t 4 --factory-startup --disable-autoexec --python-exit-code 1 -P src/v5p/"${op}_v5p.py" -- "$@"
done
for s in "$@";do timeout 95 bash src/v5/display.sh review "runs/$s/v5-01p/V5.blend";done
"$V" -u src/v5p/compare_v5p.py "$@"
"$V" -u src/v5p/audit_v5p.py "$@"
