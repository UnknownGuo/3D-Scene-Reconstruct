#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source ../env.sh
cd "$P/terrain"
mode=$1
DEST=$(realpath "$2")
[[ "$mode" == full || "$mode" == frozen ]] && [[ "$DEST" == "$PWD/rechecks/run-"* ]] || exit 2
test ! -e "$DEST/final4h"
unset TERRAIN_FINAL RAY_AUDIT INPUT_FOLDER INPUT_RAYS FOCUSED GUARDED REFINEMENT_FOLDER TERRAIN_VERSION BUILD_FOLDER
export TERRAIN_REPLAY=$DEST
run(){ bash build.sh "$@"; }
cmp qa/final.json "$DEST/qa/final.json"
run residuals.py >/dev/null
cmp qa/residuals.json "$DEST/qa/residuals.json"
run edge_patch.py $SITES
run assemble4h.py
for s in $SITES;do
 for z in "out/$s/Terrain.npz" "sample/$s.npz" "out/$s/ready.json";do cmp "final4h/$z" "$DEST/final4h/$z";done
done
cmp final4h/qa/manifest.json "$DEST/final4h/qa/manifest.json"
echo "final4h all 7 geometry, lookup, readiness and manifest files bit-exact"
TERRAIN_FINAL=final4h run height_final.py $SITES summary
cmp qa/final_height4h/summary.json "$DEST/qa/final_height4h/summary.json"
run verify_release.py final4h
cmp qa/geometry4h.json "$DEST/qa/geometry4h.json"
run ledger.py clear4h final4h $SITES
mkdir -p "$DEST/qa/final_support"
if [[ "$mode" == full ]];then
 run probe.py clear4h final4h a_full b_block
 run preserve_probe.py village_farm reservoir industrial vineyard plymouth
 REFINEMENT_FOLDER=v4g TERRAIN_FINAL=final4h run recheck.py $SITES
 run receiver.py $SITES
 run cloud_subset.py
else
 cp -a qa/final_support/. "$DEST/qa/final_support/"
fi
RAY_AUDIT=clear4h run residuals.py >/dev/null
run receiver.py summary
for z in receiver.json residuals4h.json;do cmp "qa/$z" "$DEST/qa/$z";done
for s in $SITES;do
 for suffix in _probe.npz _recheck.json _recheck.npz _rx.npz;do
  cmp "qa/final_support/$s$suffix" "$DEST/qa/final_support/$s$suffix"
 done
done
run rx_trial.py
cmp rx4i/out/a_full/Terrain.npz "$DEST/rx4i/out/a_full/Terrain.npz"
if [[ "$mode" == full ]];then
 bash trace_rx.sh
else
 mkdir -p "$DEST/rx4i/trace"
 cp -a rx4i/trace/. "$DEST/rx4i/trace/"
fi
run report_final.py
cmp qa/terrain_summary.json "$DEST/qa/terrain_summary.json"
echo "$mode final4h VERIFIED $DEST"
