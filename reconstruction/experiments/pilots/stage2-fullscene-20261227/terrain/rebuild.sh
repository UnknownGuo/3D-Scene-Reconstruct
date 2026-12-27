#!/usr/bin/env bash
set -euo pipefail
branch=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$branch/../../product12-20261226-Oc24T5Uq"
source env.sh
export MPLCONFIGDIR="$branch/mpl" DRJIT_NUM_THREADS=3 BLENDER_USER_CONFIG="$branch/blender-config"
if [[ $# == 0 ]]; then set -- $SITES; fi
for site in "$@"; do
    model="${STAGE2_PAIR_ROOT:-"$branch/paired"}/$site"
    if [[ ! -d "$model" ]]; then
        nice -n 10 "$V" "$branch/fork_ground.py" "revision2/takeover_r5/release/extracted/$site/stage2" "${STAGE2_TERRAIN_ROOT:-"$branch/out"}/$site" "$model"
    fi
    if [[ ! -f "$model/rt_check.json" ]]; then
        nice -n 10 "$RT" -u src/check_rt.py "$model/rt" "$model/rt_check.json"
    fi
    if [[ ! -f "$model/model.blend" ]]; then
        nice -n 12 "$BL" -b --factory-startup -t 3 --disable-autoexec --python-exit-code 4 --python "$P/src/blend.py" -- "$model"
    fi
    if [[ ! -f "$model/blend_check.json" ]]; then
        nice -n 12 "$BL" -b --factory-startup -t 3 --disable-autoexec "$model/model.blend" --python-exit-code 4 --python "$P/src/reopen.py" -- "$model"
    fi
done
