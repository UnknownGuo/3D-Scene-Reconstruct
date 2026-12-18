#!/bin/bash
# T13 frozen re-run: same code+config, three fresh empty dirs, full chain.
# Linux side (farm full chain + all sites' t05). The 5090 dense legs are
# driven by the Mac-side watcher (relay transfer + schtasks + pull).
set -x
cd /home/guo/data3/3D-Reconstruction/pipeline
V=/home/guo/data3/3D-Reconstruction/coarse/.venv/bin/python
GP=/home/guo/data/rt_venvs/gt_seg/bin/python
B=/home/guo/data3/tools/blender-5.2.2-linux-x64/blender
export HF_HOME=/home/guo/data/.cache_pool/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
RUN=t13_rerun
date +"T13 start %F %T"

# --- t05 fresh (three sites) ---
for s in reservoir village_farm b_block; do
  mkdir -p runs/$s/$RUN
  $V src/t05_sparse.py $s $RUN 2>&1 | tee -a ~/logs/t13_t05_$s.log | tail -2
  $V src/t05_metric_export.py runs/$s/$RUN runs/$s/freeze/freeze_v1.json 2>&1 | tail -1
  python3 src/stage_site.py runs/$s/$RUN $s 2>&1 | tail -1
  python3 src/job_manifest.py $s 2>&1 | tail -1
done
date +"T13 t05 done %T"

# --- t06 farm on the 3060 ---
RUND=runs/village_farm/$RUN
mkdir -p $RUND/dense
colmap=sleep
COLMAP=/home/guo/data3/tools/colmap/bin/colmap
$COLMAP image_undistorter --image_path $RUND/images --input_path $RUND/sparse_metric_txt --output_path $RUND/dense --output_type COLMAP --max_image_size 1600 2>&1 | tail -2
$COLMAP patch_match_stereo --workspace_path $RUND/dense --workspace_format COLMAP --PatchMatchStereo.max_image_size 1600 --PatchMatchStereo.geom_consistency true 2>&1 | tail -2
$COLMAP stereo_fusion --workspace_path $RUND/dense --input_type geometric --output_path $RUND/fused.ply 2>&1 | tail -2
date +"T13 farm t06 done %T"

# --- t07 v3 farm ---
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$GP src/t07_semantics.py village_farm $RUND/dense/images runs/village_farm/$RUN/t07_seg 2>&1 | tail -2
date +"T13 farm t07 done %T"
echo T13_LINUX_STAGE1_DONE
