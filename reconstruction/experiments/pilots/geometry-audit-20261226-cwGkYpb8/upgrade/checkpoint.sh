#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
source upgrade/setup.sh
targets=(upgrade/setup.sh upgrade/fresh.sh upgrade/run_unseen.sh upgrade/replay.sh upgrade/checkpoint.sh upgrade/approved-addendum.md upgrade/复核与恢复.md
         upgrade/src upgrade/development upgrade/config upgrade/tests upgrade/results upgrade/docs upgrade/logs
         adapter3 products/phase1 products/phase2 experiments)
for job in fit graph depth fixtures rim coverage neighbours radio review control fresh sealcontrol public parents replay archive;do
 test "$(cat "$U/logs/$job.exit")" = 0
done
for site in control_raw karlsruhe100;do
 for item in source.json models.json alignment.json fusion.json depth.json metric matches.db frozen_result.json evaluation/result.json evaluation/poses.json evaluation/checks.csv;do
   targets+=("survey/$site/v1/$item")
 done
done
for f in verified audit_ui tier_replay;do test "$(cat "$U/logs/$f.exit")" = 0;done
"$V" - <<'PY'
from seal import verify_result,W
from policy import O,load,digest
from assembly2 import locked,P2
import json
assert locked(P2)==load(O/'verification.json')['phase2']
for k,v in load(W/'products/phase3/verified.json').items():
    root=W/'survey'/v['site']/'v1'
    assert verify_result(root)['source']==v['source']
    assert digest(root/'evaluation/result.json')==v['audit_sha256']
    assert digest(root/'frozen_result.json')==v['geo_sha256']
    assert (O.parent/'docs'/(v['site']+'-review.jpg')).exists()
print('OK preflight')
PY
bash bin/checkpoint.sh 03_unseen "$@" "${targets[@]}"
