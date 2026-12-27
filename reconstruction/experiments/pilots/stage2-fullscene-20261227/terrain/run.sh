#!/usr/bin/env bash
set -euo pipefail
branch=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$branch/../../product12-20261226-Oc24T5Uq"
source env.sh
export MPLCONFIGDIR="$branch/mpl"
out=${1:-"$branch/out"}
shift || true
if [[ $# == 0 ]]; then set -- $SITES; fi
for site in "$@"; do
    case "$site" in
        reservoir) src="revision2/terrain" ;;
        *) src="terrain/final4h" ;;
    esac
    if [[ -f "$out/$site/audit.json" ]]; then continue; fi
    nice -n 10 "$V" "$branch/regularize.py" "$src/out/$site/Terrain.npz" "$src/sample/$site.npz" \
        "revision2/takeover_r5/release/extracted/$site/stage2/rt/manifest.json" "$out/$site"
done
