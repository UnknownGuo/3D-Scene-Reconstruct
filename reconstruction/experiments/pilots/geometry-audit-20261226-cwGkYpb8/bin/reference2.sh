#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/..";source env.sh
trap 'echo $? > "$W/logs/reference2.exit"' EXIT
for key in choose2 joint assemble2;do test "$(cat "logs/$key.exit")" == 0;done
source "$W/env.sh" plymouth
"$V" -u "$W/src/reference2.py"
