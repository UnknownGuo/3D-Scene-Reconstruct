#!/usr/bin/env bash
set -euo pipefail
branch=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export STAGE2_PAIR_ROOT="$branch/terrain/paired_v2"
export STAGE2_TERRAIN_ROOT="$branch/terrain/out_v2"
export STAGE2_DELIVERY_ROOT="$branch/candidate_v2"
bash "$branch/terrain/run.sh" "$STAGE2_TERRAIN_ROOT"
bash "$branch/terrain/rebuild.sh"
bash "$branch/combine_ground.sh"
