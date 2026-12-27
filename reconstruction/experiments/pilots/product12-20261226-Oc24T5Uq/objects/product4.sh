#!/usr/bin/env bash
# Run once after both architectural streams and the border terrain are frozen.
source "$(dirname "$0")/env.sh"
"$V" -B - <<'PY'
from base import *
from recheck import inventory,merge
from batch import placement_from_receipts
assert placement_from_receipts(E/'runs/dual03_min/out',SITES)==P/'buildings/base'
for s in SITES:
 d=P/'terrain/border4g/out'/s
 b=P/'buildings/product4/base';x=P/'buildings/product4/lod22'
 h=load(d/'ready.json')['sha256']
 assert sha(d/'Terrain.npz')==h==load(b/s/'ready.json')['terrain_sha']==load(x/s/'ready.json')['terrain_sha']
 with np.load(d.parent.parent/'sample'/(s+'.npz'))as z:assert str(z['terrain_sha'])==h
 left,_=inventory(b,s,True);right,_=inventory(x,s,True)
 merge(left,right)
 print(s,'base',len(left),'replacement',len(right),'verified input',h)
PY
bash batch.sh build --dest product4 --terrain terrain/border4g/out --buildings buildings/product4/base \
 --overlay buildings/product4/lod22 --compare objects/runs/dual03_min/out
"$V" -B -u product_verify.py product4
