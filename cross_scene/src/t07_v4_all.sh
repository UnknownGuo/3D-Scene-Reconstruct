#!/bin/bash
cd /home/guo/data3/3D-Reconstruction/pipeline
GP=/home/guo/data/rt_venvs/gt_seg/bin/python
export HF_HOME=/home/guo/data/.cache_pool/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
$GP src/t07_semantics.py village_farm runs/village_farm/t06_r1/dense/images runs/village_farm/t07_r4/seg 2>&1 | tee -a ~/logs/t07v4_farm.log | tail -2
$GP src/t07_semantics.py reservoir runs/reservoir/t06_r1/from5090/images runs/reservoir/t07_r4/seg 2>&1 | tee -a ~/logs/t07v4_res.log | tail -2
$GP src/t07_semantics.py b_block runs/b_block/t06_r1/from5090/images runs/b_block/t07_r4/seg 2>&1 | tee -a ~/logs/t07v4_b.log | tail -2
echo T07V4_ALL_DONE
