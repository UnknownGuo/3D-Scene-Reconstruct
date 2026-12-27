#!/bin/bash
set -euo pipefail
umask 077
W="$(cd "$(dirname "$0")/.." && pwd -P)"
B=$(cat "$W/meta/baseline")
cd "$W"
trap 'echo $? > "$W/logs/baseline.exit"' EXIT
date -u
(cd "$B"; find . -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum) > meta/base_files.sha256
sha256sum meta/base_files.sha256
/usr/bin/time -v env RENDER=0 DOCUMENT=0 bash "$B/replay.sh" "$W/replay"
cd "$W/replay"
source runtime.sh
"$V" publish/recheck.py --compare "$B"
date -u
