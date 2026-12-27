#!/usr/bin/env bash
set -euo pipefail
root="$HOME/data3/3D-Reconstruction/pipeline/pilots/product12-20261226-Oc24T5Uq"
source "$root/env.sh"
unset PYTHONPATH
export DRJIT_NUM_THREADS=3
work="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
order=(b_block reservoir industrial village_farm plymouth vineyard a_full)
for site in "${order[@]}"; do
    folder="$work/release/$site"
    until [[ -f "$folder/cold.json" ]]; do
        if [[ -f "$work/batch.exit" ]] && [[ "$(cat "$work/batch.exit")" != 0 ]]; then exit 1; fi
        sleep 2
    done
    (
        cd "$folder"
        nice -n 12 "$RT" -B -I "$root/src/smoke.py" "$folder/rt_cold.json"
    )
done
