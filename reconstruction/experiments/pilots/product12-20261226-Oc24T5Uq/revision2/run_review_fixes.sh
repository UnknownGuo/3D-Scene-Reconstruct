#!/bin/bash
set -o pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
source ./env.sh
echo "STEP fix $(date -Is)"
timeout 900 $V -u revision2/water/fix.py || exit 11
echo "STEP registry $(date -Is)"
timeout 900 $V -u revision2/sight/registry.py || exit 13
echo "STEP gates2 $(date -Is)"
timeout 900 $V -u revision2/gates2.py || exit 14
echo "REVIEW_TAIL_DONE $(date -Is)"
