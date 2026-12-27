#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" DRJIT_NUM_THREADS=2 HF_HUB_OFFLINE=1
for s in "$@";do
 "$V" src/lock.py freeze locks/d5/$s $s ground_d/out/$s arch5/$s/patch.json axis/out/$s/patch.json seat_v5/$s/patch.json
 sha256sum review/{d5.sh,physical5.py,seat5.py,test_light5.py,curb.py,ortho.py} ground_d/{ground.py,curve.cpp,curve.so,match.json,compare.json} > locks/d5/$s/upstream.sha
 for v in assembled_d5 replay_d5;do
  sha256sum --quiet -c locks/d5/$s/upstream.sha
  bash src/integrate.sh locks/d5 $s $v
  if [[ -f private/curb2/$s/patch.json ]];then SCENE=$v/$s "$V" review/test_light5.py;fi
 done
 "$V" src/lock.py compare assembled_d5/$s replay_d5/$s
 DUP=replay_d5/$s "$V" checks/test_repeat.py
 printf 'D5 VERIFIED %s
' "$s"
done
