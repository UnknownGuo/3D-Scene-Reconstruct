#!/bin/bash
# M2 v2 chain: segment -> vote -> instances -> export -> sionna smoke (macro7-v2)
set -e
PY=/home/guo/data/rt_venvs/gt_seg/bin/python
SPY=/home/guo/data/rt_venvs/sionna_rt22/bin/python
WT=/home/guo/data2/worktrees/3D-Scene-Construct_m1
G=/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem
M2=/home/guo/data2/colmap_dense/m2
cd "$WT"
export GATE_DIR="$G"
export MESH_MANIFEST="$M2/input/L1_mesh_manifest.json"
export FRAMES_CSV="$M2/input/L1_frames.csv"
export VOTE_VOCAB_PROFILE=macro7
export SEG_REGIONS=A VOTE_REGIONS=A REGIONS=A
export SEG_FRAMES="$M2/input/L1_frames.csv"   # gate3_segment reads SEG_FRAMES

echo "[chain] segmentation v2 start $(date -Is)"
export SEG_OUT="$M2/seg_v2"
"$PY" pipeline/gate3_segment.py > "$M2/seg_v2_stdout.log" 2>&1
echo "[chain] vote v2 start $(date -Is)"
export VOTE_OUT="$M2/vote_v2"
"$PY" pipeline/gate3_vote.py > "$M2/vote_v2_stdout.log" 2>&1
echo "[chain] instances v2 start $(date -Is)"
export INST_OUT="$M2/instances_v2"
"$PY" pipeline/building_instances.py > "$M2/instances_v2_stdout.log" 2>&1
echo "[chain] export v2 start $(date -Is)"
export SIONNA_OUT="$M2/sionna_v2"
"$PY" scratch/m2/make_sionna_scene.py > "$M2/export_v2_stdout.log" 2>&1
echo "[chain] sionna smoke v2 start $(date -Is)"
"$SPY" scratch/m2/sionna_smoke.py > "$M2/smoke_v2_stdout.log" 2>&1
echo "[chain] M2_V2_CHAIN_DONE $(date -Is)"
