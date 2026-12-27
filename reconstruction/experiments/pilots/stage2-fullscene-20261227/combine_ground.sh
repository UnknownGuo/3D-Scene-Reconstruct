#!/usr/bin/env bash
set -euo pipefail
umask 077
branch=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$branch/../product12-20261226-Oc24T5Uq/env.sh"
unset PYTHONPATH
export STAGE2_RT_MODULES="$P/src" BLENDER_USER_CONFIG="$branch/blender-config"
if [[ $# == 0 ]]; then set -- $SITES; fi
for site in "$@"; do
    input="${STAGE2_PAIR_ROOT:-"$branch/terrain/paired"}/$site"
    target="${STAGE2_DELIVERY_ROOT:-"$branch/candidate"}/$site"
    test -f "$input/blend_check.json"
    if [[ ! -d "$target" ]]; then
        mkdir -p "$target"
        cp -al "$input/rt" "$target/rt"
        cp -a "$input/"{load_options,rt_check,terrain_audit}.json "$target/"
    fi
    if [[ ! -f "$target/model.blend" ]]; then
        nice -n 10 "$BL" -b --factory-startup -t 3 --disable-autoexec "$input/model.blend" --python-exit-code 4 --python "$branch/blender/optimize.py" -- "$target"
    fi
    if [[ ! -f "$target/cold.json" ]]; then
        nice -n 10 "$BL" -b --factory-startup -t 3 --disable-autoexec "$target/model.blend" --python-exit-code 4 --python "$branch/blender/verify.py" -- "$target"
    fi
done
