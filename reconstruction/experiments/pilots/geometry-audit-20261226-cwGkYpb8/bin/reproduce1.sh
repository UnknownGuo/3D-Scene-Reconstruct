#!/bin/bash
# bash bin/reproduce1.sh scores | full
set -euo pipefail
cd "$(dirname "$0")/.."
mode="${1:-scores}"
case "$mode" in full|scores) ;; *)exit 2;;esac
S="$PWD"
if [[ ! -f SNAPSHOT ]];then S="$S/checkpoints/01_roofs";fi
cd "$S";test "$(cat SNAPSHOT)" = 01_roofs
sha256sum --check --quiet RECOVERY.sha256
base="$(cat meta/upstream)/pilots"
D=$(mktemp -d "$base/geometry-recheck-XXXXXXXX")
echo "OUT=$D"
cp -a env.sh src bin tests meta "$D/"
chmod -R u+w "$D"
cd "$D";mkdir -p logs products/phase1
set --;source env.sh
(cd "$B";sha256sum --check --quiet "$S/meta/base_files.sha256")
timing() { local label="$1";shift; /usr/bin/time -v "$@" > "logs/$label.log" 2>&1; echo 0 > "logs/$label.exit"; }
if [[ "$mode" == full ]];then
 timing baseline bash bin/baseline.sh
 "$V" src/regions.py meta/regions
 "$V" src/additional_zones.py
 "$V" src/assessment.py experiments/prior
 "$V" src/assessment.py experiments/current_check
 timing round1 bash bin/round1.sh
 timing ablations bash bin/ablations.sh
 (
  source "$W/env.sh" plymouth
  "$V" "$W/src/trial_v2.py" "$W/experiments/anchored" anchor B001 B004 B019
  echo 0 > "$W/logs/anchors.exit"
  "$V" "$W/src/wing_trial.py" "$W/experiments/wing5"
  echo 0 > "$W/logs/wing5.exit"
 )
 (
  source "$W/env.sh" industrial
  for n in vault vault2 vault3;do
    prefix=;if [[ $n != vault ]];then prefix="rim_v${n:5}/";fi
    "$V" "$W/src/${prefix}hall_trial.py" "$W/experiments/$n"
    echo 0 > "$W/logs/$n.exit"
  done
 )
 timing tree bash bin/tree.sh
 if [[ -e "$S/experiments/tree_fix" ]];then bash bin/tree_fix.sh;fi
 timing assemble1 bash bin/assemble1.sh
 "$V" src/verify_phase1.py products/phase1
else
 cp -a --reflink=auto "$S/experiments" "$W/"
 chmod u+w "$W/experiments"
 "$V" src/assessment.py experiments/current_check_reload
 cmp experiments/current_check_reload/fixed180.csv "$S/experiments/current_check/fixed180.csv"
 "$V" src/cohort.py products/phase1/assessment
 "$V" src/paired1.py products/phase1
fi
"$V" -m unittest discover -s tests -p 'test_*py' -v
for f in summary.json comparisons.json matched.json matched_buildings.csv matched_depth.csv by_shape.csv;do
 cmp "products/phase1/assessment/$f" "$S/products/phase1/assessment/$f"
done
printf 'MATCHED_PHASE1 %s %s\n' "$mode" "$D"
