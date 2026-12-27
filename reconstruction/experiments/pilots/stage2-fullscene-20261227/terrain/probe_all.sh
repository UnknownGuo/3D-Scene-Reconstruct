#!/usr/bin/env bash
set -euo pipefail
branch=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$branch/../../product12-20261226-Oc24T5Uq"
source env.sh
pair="${STAGE2_PAIR_ROOT:-"$branch/paired"}"
out="${STAGE2_TERRAIN_ROOT:-"$branch/out"}"
for site in $SITES; do
    test -f "$pair/$site/rt_check.json"
    nice -n 12 "$RT" -u "$branch/probes.py" "revision2/takeover_r5/release/extracted/$site/stage2/rt" \
        "$pair/$site/rt" "$out/$site/review.npz" qa/r04 "$pair/$site/physics.json"
done
