#!/usr/bin/env bash
# Gate1 — B 区路线并行（正确顺序：先 view_graph_calibrator 独占写库，再并行两个 mapper）
set -uo pipefail
G1=/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/sfm_branch/gate1
LC=/home/guo/bin/lab-colmap
cd "$G1"
touch "$G1/.lock_prior_B" "$G1/.lock_global_B"
echo "[seq] view_graph_calibrator $(date +%T)"
$LC colmap view_graph_calibrator --database_path "$G1/B_colmap410.db" > "$G1/B_routeB_calib.log" 2>&1
echo "[seq] calibrator rc=$? $(date +%T)"
# ---- 并行：Route A(B) 与 Route B(B) ----
(
  rm -rf "$G1/outB_prior"; mkdir -p "$G1/outB_prior"
  $LC colmap pose_prior_mapper \
    --database_path "$G1/B_colmap410.db" --image_path "$G1/B_images" --output_path "$G1/outB_prior" \
    --overwrite_priors_covariance 1 \
    --prior_position_std_x 0.02 --prior_position_std_y 0.02 --prior_position_std_z 0.03 \
    > "$G1/B_routeA.log" 2>&1
  echo "[par] B routeA rc=$? $(date +%T)"
  rm -f "$G1/.lock_prior_B"
) &
P1=$!
(
  rm -rf "$G1/outB_global_raw"; mkdir -p "$G1/outB_global_raw"
  $LC colmap global_mapper \
    --database_path "$G1/B_colmap410.db" --image_path "$G1/B_images" --output_path "$G1/outB_global_raw" \
    > "$G1/B_routeB_global.log" 2>&1
  echo "[par] B global_mapper rc=$? $(date +%T)"
  mkdir -p "$G1/outB_global/0"
  $LC colmap model_aligner \
    --input_path "$G1/outB_global_raw/0" --output_path "$G1/outB_global/0" \
    --database_path "$G1/B_colmap410.db" --alignment_max_error 0.15 \
    > "$G1/B_routeB_align.log" 2>&1
  echo "[par] B model_aligner rc=$? $(date +%T)"
  rm -f "$G1/.lock_global_B"
) &
P2=$!
wait $P1 $P2
echo "B_PARALLEL_DONE $(date +%T)"
