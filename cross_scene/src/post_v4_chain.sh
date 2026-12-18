#!/bin/bash
cd /home/guo/data3/3D-Reconstruction/pipeline
V=/home/guo/data3/3D-Reconstruction/coarse/.venv/bin/python
B=/home/guo/data3/tools/blender-5.2.2-linux-x64/blender
while ! grep -q "T07V4_ALL_DONE" ~/logs/t07_v4_all.log 2>/dev/null; do sleep 60; done
echo "[v4chain] semantics done, votes $(date +%T)"
for s in village_farm reservoir b_block; do $V src/vote3d.py $s 2>&1 | tee -a ~/logs/v4_vote_$s.log | tail -1; done
for s in reservoir village_farm b_block; do $V src/t08_fuse.py $s 2>&1 | tee -a ~/logs/v4_fuse_$s.log | tail -1; done
for s in reservoir village_farm b_block; do $V src/t09_terrain.py $s 2>&1 | tee -a ~/logs/v4_t09_$s.log | tail -1; done
for s in reservoir village_farm b_block; do $V src/t09_backtest.py $s 2>&1 | tee -a ~/logs/v4_bt_$s.log | tail -1; done
for s in reservoir village_farm b_block; do $V src/t10_objects.py $s 2>&1 | tee -a ~/logs/v4_t10_$s.log | tail -1; done
for s in reservoir village_farm b_block; do $B -b -P src/t11_build.py -- $s 2>&1 | grep saved; $B -b -P src/t11_render.py -- $s 2>&1 | grep rendered; $V src/t12_evidence.py $s 2>&1 | tail -1; $B -b -P src/t11_verify.py -- $s 2>&1 | grep edit_persisted; done
echo V4_CHAIN_ALL_DONE $(date +%T)
