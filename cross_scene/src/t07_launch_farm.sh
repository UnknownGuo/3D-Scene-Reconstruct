#!/bin/bash
# Wait for farm fusion to finish, then run T07 on the freed 3060.
cd ~/data3/3D-Reconstruction/pipeline
while ! grep -q "FUSION_RC=0" ~/logs/t06_village.log 2>/dev/null; do sleep 60; done
GP=~/data/rt_venvs/gt_seg/bin/python
export HF_HOME=$HOME/data/.cache_pool/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$GP src/t07_semantics.py village_farm runs/village_farm/t06_r1/dense/images runs/village_farm/t07_r1/seg 2>&1 | tee -a ~/logs/t07_village.log
