#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/runtime.sh"
"$V" "$X/src/qualify.py"
mkdir -p "$X/logs" "$X/checks"
run_scene_group() {
    local s phase log failed=0
    for s in "$@";do
        for phase in catalog fit views adaptive export proof;do
            log="$X/logs/${s}_${phase}.log"
            echo "START $s $phase $(date -u +%FT%TZ)"
            if ! bash "$X/batch.sh" "$s" "$phase" >"$log" 2>&1;then
                echo "ERROR $s $phase"
                tail -16 "$log";failed=1;break
            fi
            tail -1 "$log"
            echo "DONE $s $phase $(date -u +%FT%TZ)"
        done
    done
    return "$failed"
}
# Two independent workers. Each writes only to its own run directories and logs.
run_scene_group plymouth & left=$!
run_scene_group industrial vineyard village_farm b_block reservoir & right=$!
rc=0
wait "$left" || rc=1
wait "$right" || rc=1
[[ "$rc" == 0 ]] || exit 66
"$V" "$X/src/complete.py"
