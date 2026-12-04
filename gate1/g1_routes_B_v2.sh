#!/usr/bin/env bash
# Gate1 B 区 v3：严格分步 + 显式 rc 检查。step1 calibrator(20min 硬超时，超时跳过并记录)；
# step2 并行 pose_prior_mapper + global_mapper；每步产物落盘后验证。
set -uo pipefail
G1=/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/sfm_branch/gate1
LC=/home/guo/bin/lab-colmap
cd "$G1"
log() { echo "[$(date +%T)] $*" >> "$G1/B_pipeline_status.log"; }
log "=== B 区 v3 启动 ==="
log "step1: view_graph_calibrator（独占，超时 1200s）"
rm -f "$G1/B_routeB_calib.log"
timeout 1200 $LC colmap view_graph_calibrator --database_path "$G1/B_colmap410.db" > "$G1/B_routeB_calib.log" 2>&1
RC1=$?
log "step1 rc=$RC1（12408=超时跳过，0=成功）"
if [ -s "$G1/B_routeB_calib.log" ] && grep -q "completed successfully" "$G1/B_routeB_calib.log"; then
  log "step1 校准成功"
else
  log "step1 校准未完成/跳过（global_mapper 会自行精化内参），如实记录"
fi
log "step2: 并行 pose_prior_mapper + global_mapper"
rm -rf "$G1/outB_prior" "$G1/outB_global_raw"; mkdir -p "$G1/outB_prior" "$G1/outB_global_raw"
(
  $LC colmap pose_prior_mapper \
    --database_path "$G1/B_colmap410.db" --image_path "$G1/B_images" --output_path "$G1/outB_prior" \
    --overwrite_priors_covariance 1 \
    --prior_position_std_x 0.02 --prior_position_std_y 0.02 --prior_position_std_z 0.03 \
    > "$G1/B_routeA.log" 2>&1
  RC=$?
  log "routeA(prior) rc=$RC $( [ -f "$G1/outB_prior/0/images.bin" ] && echo model_ok || echo model_missing )"
) &
P1=$!
(
  $LC colmap global_mapper \
    --database_path "$G1/B_colmap410.db" --image_path "$G1/B_images" --output_path "$G1/outB_global_raw" \
    > "$G1/B_routeB_global.log" 2>&1
  RC=$?
  log "global_mapper rc=$RC"
  if [ -f "$G1/outB_global_raw/0/images.bin" ]; then
    rm -rf "$G1/outB_global"; mkdir -p "$G1/outB_global/0"
    $LC colmap model_aligner \
      --input_path "$G1/outB_global_raw/0" --output_path "$G1/outB_global/0" \
      --database_path "$G1/B_colmap410.db" --alignment_max_error 0.15 \
      > "$G1/B_routeB_align.log" 2>&1
    log "model_aligner rc=$? $( [ -f "$G1/outB_global/0/images.bin" ] && echo model_ok || echo model_missing )"
  else
    log "global_mapper 无模型，aligner 跳过"
  fi
) &
P2=$!
wait $P1 $P2
log "=== B 区 v3 全部结束 ==="
