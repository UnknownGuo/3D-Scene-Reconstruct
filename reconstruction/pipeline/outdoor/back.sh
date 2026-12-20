#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
s=$1
batch=$2
from=$3
for mode in observation votes builders export;do
 if [ "$mode" = "$from" ];then from=running;fi
 test "$from" = running || continue
 echo "$(date -Is) $mode $s"
 if test "$mode" = export;then bash export.sh "$s" "$batch"
 else "$V" -u "$mode.py" "$s" "$batch"
 fi
done
test "$from" = running
