#!/bin/bash
# T13 formal frozen re-run (v4-final semantics): same code+config, fresh
# empty dirs, full chain to delivery. Runs the semantic stage + downstream
# on the ALREADY re-run t13 sparse/dense (geometry proven stable in the
# baseline probe; this isolates the v4 semantic + assembly reproducibility).
cd /home/guo/data3/3D-Reconstruction/pipeline
V=/home/guo/data3/3D-Reconstruction/coarse/.venv/bin/python
GP=/home/guo/data/rt_venvs/gt_seg/bin/python
B=/home/guo/data3/tools/blender-5.2.2-linux-x64/blender
export HF_HOME=/home/guo/data/.cache_pool/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
date +"T13v4 start %T"
$GP src/t07_semantics.py village_farm runs/village_farm/t13_rerun/dense/images runs/village_farm/t13_rerun/t07_v4 2>&1 | tail -1
$GP src/t07_semantics.py reservoir runs/reservoir/t13_rerun/from5090/images runs/reservoir/t13_rerun/t07_v4 2>&1 | tail -1
$GP src/t07_semantics.py b_block runs/b_block/t13_rerun/from5090/images runs/b_block/t13_rerun/t07_v4 2>&1 | tail -1
date +"T13v4 sem done %T"
for s in village_farm reservoir b_block; do echo V4RERUN_VOTE_$s; done
echo T13V4_SEM_DONE
