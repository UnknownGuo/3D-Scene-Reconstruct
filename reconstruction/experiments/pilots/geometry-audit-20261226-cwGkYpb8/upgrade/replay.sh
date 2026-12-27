#!/bin/bash
# Replay from saved candidates without fitting, touching the survey or modifying any parent.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
S=$PWD
if [[ -e SNAPSHOT ]];then
 test "$(cat SNAPSHOT)" = 03_unseen
 sha256sum --check --quiet RECOVERY.sha256
fi
d=$(mktemp -d "$(cat meta/upstream)/pilots/geometry-replay-XXXXXX")
echo "Isolated replay at $d"
mkdir -p "$d/upgrade" "$d/products"
cp -a --reflink=auto env.sh meta src tests experiments "$d/"
cp -a --reflink=auto products/phase1 products/phase2 "$d/products/"
cp -a --reflink=auto upgrade/setup.sh upgrade/src upgrade/tests upgrade/development upgrade/results "$d/upgrade/"
cd "$d"
chmod -R u+w "$d"
unset SECOND
set --
source upgrade/setup.sh
"$V" -m unittest discover -s tests -v
"$V" -m unittest discover -s upgrade/tests -v
"$V" upgrade/src/policy.py
"$V" upgrade/development/verify.py
for target in rules/decisions.json rules/issues.json rules/losses.json rules/summary.json verification.json fixed180.json;do
 cmp "upgrade/results/$target" "$S/upgrade/results/$target"
done
echo "PASS fixed180, 6 reports, no input data rewritten"
