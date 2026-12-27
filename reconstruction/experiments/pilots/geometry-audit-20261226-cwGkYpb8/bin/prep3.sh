#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
id="$1"
[[ "$id" =~ ^[A-Za-z0-9_-]+$ ]]
trap 'echo $? > "logs/prep3-$id.exit"' EXIT
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv
for task in photogrammetry grid semantic objects;do
 echo "$task start $(date -u)"
 /usr/bin/time -v bash bin/survey3.sh "$task" "$id" >"logs/$id-$task.log" 2>&1
 echo "$task OK $(date -u)"
done
