#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
trap 'echo $? > "$W/logs/tbbr_source.exit"' EXIT
d="$W/incoming/zenodo-7360996"; mkdir -p "$d"; cd "$d"
url='https://zenodo.org/records/7360996/files/Flug_100.zip?download=1'
printf '%s\n' "$url" > SOURCE_URL
"$V" "$W/src/fetch_range.py" "$url" Flug_100.zip 1767782983 5a55796695963914702d3c9298f3bea7 2 8388608
sha256sum Flug_100.zip > flight.sha256
chmod a-w Flug_100.zip flight.sha256
date -u
