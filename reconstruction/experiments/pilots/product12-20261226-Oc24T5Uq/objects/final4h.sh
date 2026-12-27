#!/usr/bin/env bash
# Version-pinned all-site execution. Use a fresh job name for a new replay.
source "$(dirname "$0")/env.sh"
job="$1"
[[ "$job" =~ ^[[:alnum:]_-]+$ && ! -e "$E/runs/$job" ]]
"$V" -B - <<'PY'
from base import *
from recheck import inventory,merge
from batch import placement_from_receipts
assert placement_from_receipts(E/'runs/dual03_min/out',SITES)==P/'buildings/base'
for s in SITES:
 d=P/'terrain/final4h/out'/s
 b=P/'buildings/final4h/base';x=P/'buildings/final4h/lod22'
 h=load(d/'ready.json')['sha256']
 assert sha(d/'Terrain.npz')==h==load(b/s/'ready.json')['terrain_sha']==load(x/s/'ready.json')['terrain_sha']
 with np.load(d.parent.parent/'sample'/(s+'.npz'))as z:assert str(z['terrain_sha'])==h
 left,_=inventory(b,s,True);right,_=inventory(x,s,True)
 merge(left,right)
 print(s,'base',len(left),'replacement',len(right),'verified input',h)
PY
if ! test -e "$E/qa/final4h.json"
then
 "$V" -B -u border_validate.py terrain/final4h/out final4h.json
fi
"$V" -B - <<'PY'
from base import *
q=load('qa/final4h.json')
assert set(q)==set(SITES)
for k,v in q.items():assert v['terrain_sha']==sha(P/'terrain/final4h/out'/k/'Terrain.npz')
PY
bash batch.sh build --dest "$job" --terrain terrain/final4h/out --buildings buildings/final4h/base \
 --overlay buildings/final4h/lod22 --compare objects/runs/dual03_min/out
"$V" -B -u product_verify.py "$job"
"$V" -B -u seal.py "$job"
cd "$P"
sha256sum --quiet -c "$E/runs/$job/qa/signatures.sha256"
echo FINAL_VERIFIED
