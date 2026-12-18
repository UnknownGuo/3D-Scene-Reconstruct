#!/bin/bash
# T07 chain on the 3060: farm (after fusion) -> reservoir -> b (after its pull)
cd /home/guo/data3/3D-Reconstruction/pipeline
GP=/home/guo/data/rt_venvs/gt_seg/bin/python
export HF_HOME=/home/guo/data/.cache_pool/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

while ! grep -q "FUSION_RC=0" ~/logs/t06_village.log 2>/dev/null; do sleep 60; done
echo "[chain] farm fusion done, starting T07 farm $(date +%T)"
$GP src/t07_semantics.py village_farm runs/village_farm/t06_r1/dense/images runs/village_farm/t07_r1/seg 2>&1 | tee -a ~/logs/t07_village.log

echo "[chain] T07 reservoir $(date +%T)"
$GP src/t07_semantics.py reservoir runs/reservoir/t06_r1/from5090/images runs/reservoir/t07_r1/seg 2>&1 | tee -a ~/logs/t07_reservoir.log

while [ ! -f runs/b_block/t06_r1/from5090/fused.ply ]; do sleep 120; done
echo "[chain] T07 b $(date +%T)"
$GP src/t07_semantics.py b_block runs/b_block/t06_r1/from5090/images runs/b_block/t07_r1/seg 2>&1 | tee -a ~/logs/t07_b.log
echo "[chain] T07 all done $(date +%T)"
