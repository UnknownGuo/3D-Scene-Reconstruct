#!/usr/bin/env bash
set -euo pipefail
cd "$RR"; freeze=locks/g2; export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
for site in "$@";do
  echo "$site" BEGIN; date -Is
  ("$V" -u src/lock.py freeze "$freeze/$site" "$site" "ground_b/candidate/$site" "arch/out/$site/patch.json" "axis/out/$site/patch.json" "seat_v3/$site/patch.json") || { echo FREEZE_FAIL "$site";continue; }
  for out in assembled_g2 replay_g2;do
    if bash src/integrate.sh "$freeze" "$site" "$out";then echo SUCCESS "$out/$site";else echo GATE_FAIL "$out/$site";fi
    if [[ ! -s "$out/$site/proof.json" ]]; then break;fi
  done
  if [[ -s replay_g2/$site/proof.json ]];then
    if "$V" src/lock.py compare assembled_g2/"$site" replay_g2/"$site" && DUP=replay_g2/"$site" "$V" checks/test_repeat.py;then echo MATCHED "$site";else echo REPLAY_FAIL "$site";fi
  fi
  date -Is
done
