#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source ../env.sh
cd "$P/terrain"
out=$(mktemp ./hashes-XXXXXXXX)
{
  printf '%s\n' ../env.sh ../src/{exchange,observations,core,rays,endpoints,check_clearance,sight_check,rtmodel}.py
  printf '%s\n' *.py *.sh PROTOCOL.md G2复核.md README.md
  printf '%s\n' qa/{geometry4h.json,residuals4h.json,receiver.json,terrain_summary.json,height4h.png,receiver4h.png,air_rows.npz,air.json}
  find final4h qa/clear qa/height qa/final_height4h qa/cross qa/paired/clear4h qa/final_support rx4i/qa rx4i/trace -type f -print
  for s in $SITES;do
    printf '%s\n' "../qa/clear4h/$s/results.json" "../qa/clear4h/$s/hits.npz" "../qa/clear4h/$s/support_exact.npz" "../qa/paired4h/$s.npz"
  done
} | sort -u | while IFS= read -r f; do sha256sum "$f"; done >"$out"
mv "$out" SHA256SUMS
sha256sum -c --quiet SHA256SUMS
wc -l SHA256SUMS
