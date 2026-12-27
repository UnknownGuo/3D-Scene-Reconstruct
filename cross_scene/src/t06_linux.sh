#!/bin/bash
# T06 dense reconstruction on the Linux host (RTX 3060) for one site.
# Usage: bash t06_linux.sh <site>
set -exuo pipefail
SITE=$1
if [[ -z "$SITE" || "$SITE" == */* || "$SITE" == . || "$SITE" == .. ]]; then
  echo "expected a single site name" >&2
  exit 2
fi
PIPE=$HOME/data3/3D-Reconstruction/pipeline
RUN=$PIPE/runs/$SITE/t05_r1
DENSE=$PIPE/runs/$SITE/t06_r1
COLMAP=$HOME/data3/tools/colmap/bin/colmap
run_colmap() {
  local step=$1 status=0
  shift
  "$COLMAP" "$@" || status=$?
  echo "${step}_RC=$status"
  return "$status"
}
mkdir -p "$DENSE"
date +"T06 $SITE start %F %T" 
run_colmap UNDISTORT image_undistorter \
  --image_path "$RUN/images" \
  --input_path "$RUN/sparse_metric_txt" \
  --output_path "$DENSE/dense" \
  --output_type COLMAP --max_image_size 1600
nvidia-smi --query-gpu=memory.used --format=csv,noheader
run_colmap PATCHMATCH patch_match_stereo \
  --workspace_path "$DENSE/dense" --workspace_format COLMAP \
  --PatchMatchStereo.max_image_size 1600 \
  --PatchMatchStereo.geom_consistency true
run_colmap FUSION stereo_fusion \
  --workspace_path "$DENSE/dense" \
  --input_type geometric --output_path "$DENSE/fused.ply"
date +"T06 $SITE end %F %T"
