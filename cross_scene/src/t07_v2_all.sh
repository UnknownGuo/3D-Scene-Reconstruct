#!/bin/bash
cd /home/guo/data3/3D-Reconstruction/pipeline
GP=/home/guo/data/rt_venvs/gt_seg/bin/python
export HF_HOME=/home/guo/data/.cache_pool/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$GP src/t07_semantics.py village_farm runs/village_farm/t06_r1/dense/images runs/village_farm/t07_r2/seg 2>&1 | tee -a ~/logs/t07v2_farm.log
$GP src/t07_semantics.py reservoir runs/reservoir/t06_r1/from5090/images runs/reservoir/t07_r2/seg 2>&1 | tee -a ~/logs/t07v2_res.log
$GP src/t07_semantics.py b_block runs/b_block/t06_r1/from5090/images runs/b_block/t07_r2/seg 2>&1 | tee -a ~/logs/t07v2_b.log
echo T07V2_ALL_DONE $(date +%T)
