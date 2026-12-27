#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/runtime.sh"
rc=0
for site in "$@";do
    echo "START $site $(date -u +%FT%TZ)"
    for step in catalog fit views;do
        f="logs/${site}_$step"
        if ! bash batch.sh "$site" "$step" > "$f.log" 2>&1;then
            echo "ERROR $f";tail -12 "$f.log";rc=1;break
        fi
        echo "DONE $f $(date -u +%FT%TZ)";tail -1 "$f.log"
    done
done
exit "$rc"
