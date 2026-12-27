#!/bin/bash
# Invoke from a snapshot or from the independent development workspace.
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
mode="$1";case "$mode" in scores|full);; *) exit 2;; esac
S="$PWD";if [[ ! -r SNAPSHOT ]];then S="$PWD/checkpoints/02_topology";fi
cd "$S";test "$(cat SNAPSHOT)" == 02_topology
sha256sum --check --quiet RECOVERY.sha256
D=$(mktemp -d "$(cat meta/upstream)/pilots/topology-recheck-XXXXXXXX")
echo "OUT=$D"
cp -a --reflink=auto src bin tests env.sh meta experiments docs "$D/"
cd "$D";chmod -R u+w "$D"
set --;unset SECOND;source env.sh
(cd "$B";sha256sum --check --quiet "$S/meta/base_files.sha256")
A=products/phase2
timing(){ local label="$1";shift; /usr/bin/time -v "$@" > "logs/$label.log" 2>&1; echo 0 >"logs/$label.exit"; }
if [[ "$mode" == scores ]];then
 cp -a --reflink=auto "$S/logs" "$S/products" .
 chmod -R u+w products logs
 mv "$A/assessment" assessment_saved
 timing choose2 bash bin/choose2.sh
 timing reference2 bash bin/reference2.sh
else
 mkdir -p logs "$A/scenes"
 cp -a --reflink=auto "$S/$A/inputs" "$S/$A/reference" "$A/"
 timing identity bash bin/identity.sh
 timing extent bash bin/extent.sh
 timing neighbours bash bin/neighbours.sh
 timing suspects bash bin/suspects.sh
 timing accessory bash bin/accessory.sh
 timing entry bash bin/entry.sh
 timing opening bash bin/opening.sh
 timing recession bash bin/recession.sh
 timing choose2 bash bin/choose2.sh
 timing joint bash bin/joint.sh
 timing assemble2 bash bin/assemble2.sh
 timing reference2 bash bin/reference2.sh
 timing figures2 bash bin/figures2.sh
fi
timing transitions bash bin/transitions.sh
timing tests2 "$V" -m unittest discover -s tests -v
"$V" src/verify_phase2.py
for compare in fixed180.csv protection.csv comparisons.csv attempts.csv neighbours.csv cohorts.csv identity.csv diagnostic.csv applied.csv ray_transitions.csv unresolved_objects.csv external/matches.csv external/comparison.csv;do
 cmp "$A/assessment/$compare" "$S/$A/assessment/$compare"
done
echo 'REPRODUCED phase2 13 tables and integrity checks'
