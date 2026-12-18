#!/bin/bash
cd /home/guo/data3/3D-Reconstruction/pipeline
V=/home/guo/data3/3D-Reconstruction/coarse/.venv/bin/python
while [ ! -f /home/guo/data3/3D-Reconstruction/pipeline/runs/b_block/t07_r3/summary.json ]; do sleep 30; done
echo "[chain] T07 v2 done, starting votes $(date +%T)"
for s in village_farm reservoir b_block; do
  $V src/vote3d.py $s 2>&1 | tee -a ~/logs/vote_$s.log
done
echo "[chain] votes done, t08 fuse $(date +%T)"
for s in reservoir village_farm b_block; do
  $V src/t08_fuse.py $s 2>&1 | tee -a ~/logs/t08fuse_$s.log
done
echo "[chain] t08 done, t09 terrain $(date +%T)"
for s in reservoir village_farm b_block; do
  $V src/t09_terrain.py $s 2>&1 | tee -a ~/logs/t09_$s.log
done
echo "[chain] POST_V2_ALL_DONE $(date +%T)"
