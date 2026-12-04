#!/usr/bin/env bash
# Gate1 Step4 — labwire COLMAP 4.1.0：路线 A(pose_prior_mapper) + 路线 B(全局法)。
# 用法: g1_routes_410.sh <A|B>
# 前置: gate1/<tag>_colmap410.db（移植+先验注入后）、gate1/<tag>_images/
# 产物: gate1/out{A|B}_prior/  与  gate1/out{A|B}_global/
set -uo pipefail
TAG="${1:?usage: g1_routes_410.sh A|B}"
G1_CHK=/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/sfm_branch/gate1
if [ -f "$G1_CHK/.skip_${TAG}" ]; then
  echo "skip tag $TAG（已由外部并行任务接管，见 B_pipeline_status.log）"
  exit 0
fi
G1=/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/sfm_branch/gate1
DB="$G1/${TAG}_colmap410.db"
IMG="$G1/${TAG}_images"
LC=/home/guo/bin/lab-colmap
cd "$G1"
if [ -f "$G1/.lock_prior_${TAG}" ] || [ -f "$G1/out${TAG}_prior/0/images.bin" ]; then
  echo "skip routeA $TAG（已被并行任务持有或已完成）"
else
echo "### [$TAG] Route A: pose_prior_mapper (prior std 0.02/0.02/0.03)"
rm -rf "$G1/out${TAG}_prior"; mkdir -p "$G1/out${TAG}_prior"
touch "$G1/.lock_prior_${TAG}"
$LC colmap pose_prior_mapper \
  --database_path "$DB" --image_path "$IMG" --output_path "$G1/out${TAG}_prior" \
  --overwrite_priors_covariance 1 \
  --prior_position_std_x 0.02 --prior_position_std_y 0.02 --prior_position_std_z 0.03 \
  > "$G1/${TAG}_routeA.log" 2>&1
rm -f "$G1/.lock_prior_${TAG}"
echo "routeA rc=$? log=$G1/${TAG}_routeA.log"
fi
if [ -f "$G1/.lock_global_${TAG}" ] || [ -f "$G1/out${TAG}_global/0/images.bin" ]; then
  echo "skip routeB $TAG（已被并行任务持有或已完成）"
else
touch "$G1/.lock_global_${TAG}"
echo "### [$TAG] Route B: view_graph_calibrator -> global_mapper -> model_aligner"
$LC colmap view_graph_calibrator --database_path "$DB" >> "$G1/${TAG}_routeB.log" 2>&1
echo "view_graph_calibrator rc=$?"
rm -rf "$G1/out${TAG}_global_raw"; mkdir -p "$G1/out${TAG}_global_raw"
$LC colmap global_mapper \
  --database_path "$DB" --image_path "$IMG" --output_path "$G1/out${TAG}_global_raw" \
  >> "$G1/${TAG}_routeB.log" 2>&1
echo "global_mapper rc=$?"
rm -rf "$G1/out${TAG}_global"; mkdir -p "$G1/out${TAG}_global"
$LC colmap model_aligner \
  --input_path "$G1/out${TAG}_global_raw/0" --output_path "$G1/out${TAG}_global/0" \
  --use_position_priors 1 \
  >> "$G1/${TAG}_routeB.log" 2>&1
rm -f "$G1/.lock_global_${TAG}"
echo "model_aligner rc=$? (模型已转存 out${TAG}_global/0)"
fi
echo "ROUTES_DONE $TAG"
