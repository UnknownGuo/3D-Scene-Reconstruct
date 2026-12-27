#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source ../env.sh
cd "$P/terrain"
mode=${1:-frozen}
case "$mode" in
 full|frozen) ;;
 *) echo "usage: bash replay.sh [full|frozen]" >&2; exit 2 ;;
esac
unset INPUT_FOLDER INPUT_RAYS FOCUSED GUARDED REFINEMENT_FOLDER TERRAIN_VERSION BUILD_FOLDER
mkdir -p rechecks
DEST=$(mktemp -d "$P/terrain/rechecks/run-XXXXXXXX")
export TERRAIN_REPLAY=$DEST
echo "$mode $DEST"
mkdir -p "$DEST"/{work,out,qa/{height,final_height,clear,cross},sample}
cp PROTOCOL.md "$DEST/"
cp qa/air_rows.npz "$DEST/qa/"
cp -a qa/cross/. "$DEST/qa/cross/"
run(){ bash build.sh "$@"; }
exact(){
 for s in $SITES; do
  p="$1/out/$s/Terrain.npz"
  cmp "$p" "$DEST/$p"
 done
 echo "$1 geometry and metadata bit-exact"
}
run mesh.py $SITES
for x in out qa sample; do cp -a "$DEST/release3/$x/." "$DEST/$x/"; done
exact .
if [[ "$mode" == full ]]; then
 run clearscan.py $SITES
 run holdout.py $SITES summary
else
 cp -a qa/clear/. "$DEST/qa/clear/"
 cp -a qa/height/. "$DEST/qa/height/"
fi
REFINEMENT_FOLDER=v4e bash guard.sh $SITES
exact v4e
run ledger.py clear4e v4e $SITES
for s in $SITES;do cmp "qa/paired/clear4e/$s.npz" "$DEST/qa/paired/clear4e/$s.npz";done
if [[ "$mode" == full ]]; then
 REFINEMENT_FOLDER=v4e run recheck.py $SITES
 run probe.py clear4e v4e $SITES
else
 cp -a v4e/qa/*_{probe,recheck}.npz "$DEST/v4e/qa/"
fi
REFINEMENT_FOLDER=v4g bash focus.sh $SITES
exact v4g
run add_border.py --input v4g --dest border4g
exact border4g
run targetcheck.py v4g $SITES
run ledger.py clear4g border4g $SITES
if [[ "$mode" == full ]]; then
 run probe.py clear4g border4g $SITES
 REFINEMENT_FOLDER=v4g run recheck.py $SITES
else
 cp -a border4g/qa/*_probe.npz "$DEST/border4g/qa/"
 cp -a v4g/qa/*_recheck.json "$DEST/v4g/qa/"
fi
run height_final.py $SITES summary
cmp qa/final_height/summary.json "$DEST/qa/final_height/summary.json"
run verify_release.py
cmp qa/final.json "$DEST/qa/final.json"
echo "$mode verified $DEST"
