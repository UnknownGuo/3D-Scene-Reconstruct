#!/bin/bash
set -x
source /home/guo/data2/tools/colmap/env.sh
cd /home/guo/data2/worktrees/3D-Scene-Construct_r4
W=runs/r4/T15_geometry_diagnosis/roofsouth25_2048
A=/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/sfm_branch/gate1/A_images
S=/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/sfm_branch/gate1/outA_prior/0
L=runs/r4/T15_geometry_diagnosis/roofsouth25_images.txt
date
colmap image_undistorter --image_path "$A" --input_path "$S" --output_path "$W" \
  --image_list_path "$L" --max_image_size 2048 --output_type COLMAP
date
mkdir -p "$W/stereo/depth_maps" "$W/stereo/normal_maps"
/home/guo/data/rt_venvs/gt_seg/bin/python - "$W" <<'PY'
import sys
W = sys.argv[1]
names = [l.strip() for l in open('runs/r4/T15_geometry_diagnosis/roofsouth25_images.txt') if l.strip()]
with open(W + '/stereo/patch-match.cfg', 'w') as f:
    for n in names:
        f.write(n + '\n' + ', '.join(m for m in names if m != n) + '\n')
print('cfg views', len(names))
PY
colmap patch_match_stereo --workspace_path "$W" --workspace_format COLMAP \
  --PatchMatchStereo.geom_consistency 1 --PatchMatchStereo.max_image_size 2048 \
  --PatchMatchStereo.gpu_index 0
date
colmap stereo_fusion --workspace_path "$W" --workspace_format COLMAP \
  --input_type geometric --output_path "$W/fused.ply" --StereoFusion.max_image_size 2048
date
colmap poisson_mesher --input_path "$W/fused.ply" --output_path "$W/meshed-roofsouth25.ply" \
  --PoissonMeshing.trim 10
date
echo DONE
