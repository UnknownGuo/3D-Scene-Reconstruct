#!/bin/bash
# after farm fusion -> geometric water pre-pass for farm; same for b after pull
cd /home/guo/data3/3D-Reconstruction/pipeline
V=/home/guo/data3/3D-Reconstruction/coarse/.venv/bin/python
while ! grep -q "FUSION_RC=0" ~/logs/t06_village.log; do sleep 60; done
mkdir -p runs/village_farm/t06_r1/from5090
ln -sfn /home/guo/data3/3D-Reconstruction/pipeline/runs/village_farm/t06_r1/fused.ply runs/village_farm/t06_r1/from5090/fused.ply
$V src/t08_water_geo.py village_farm 2>&1 | tail -8 | tee -a ~/logs/t08_farm.log
while [ ! -f runs/b_block/t06_r1/from5090/fused.ply ]; do sleep 120; done
$V src/t08_water_geo.py b_block 2>&1 | tail -8 | tee -a ~/logs/t08_b.log
echo T08-GEO-DONE $(date +%T)
