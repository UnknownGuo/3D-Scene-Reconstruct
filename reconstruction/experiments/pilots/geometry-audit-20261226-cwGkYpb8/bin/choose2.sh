#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/..";source env.sh
trap 'echo $? > "$W/logs/choose2.exit"' EXIT
for key in identity extent neighbours suspects accessory entry opening recession;do test "$(cat "logs/$key.exit")" == 0;done
"$V" -u src/choose2.py
