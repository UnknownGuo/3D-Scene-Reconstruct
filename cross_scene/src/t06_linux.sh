#!/bin/bash
# T06 dense reconstruction on the Linux host (RTX 3060) for one site.
# Usage: bash t06_linux.sh <site>
set -x
SITE=$1
PIPE=$HOME/data3/3D-Reconstruction/pipeline
RUN=$PIPE/runs/$SITE/t05_r1
DENSE=$PIPE/runs/$SITE/t06_r1
COLMAP=$HOME/data3/tools/colmap/bin/colmap
mkdir -p "$DENSE"
date +"T06 $SITE start %F %T" 
$COLMAP image_undistorter \
  --image_path "$RUN/images" \
  --input_path "$RUN/sparse_metric_txt" \
  --output_path "$DENSE/dense" \
  --output_type COLMAP --max_image_size 1600
echo "UNDISTORT_RC=$?"
nvidia-smi --query-gpu=memory.used --format=csv,noheader
$COLMAP patch_match_stereo \
  --workspace_path "$DENSE/dense" --workspace_format COLMAP \
  --PatchMatchStereo.max_image_size 1600 \
  --PatchMatchStereo.geom_consistency true
echo "PATCHMATCH_RC=$?"
$COLMAP stereo_fusion \
  --workspace_path "$DENSE/dense" \
  --input_type geometric --output_path "$DENSE/fused.ply"
echo "FUSION_RC=$?"
date +"T06 $SITE end %F %T"
