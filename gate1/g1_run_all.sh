#!/usr/bin/env bash
# Gate1 主流水线：移植 A/B 库 -> 逐区跑路线 A(pose_prior_mapper) + 路线 B(global)
set -uo pipefail
REPO=/home/guo/data/南航读博/19.code/3D-Scene-Construct
G1=/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/sfm_branch/gate1
PY=/home/guo/data/rt_venvs/param_est/bin/python
cd "$REPO"
for TAG in A B; do
  echo "=== transplant $TAG $(date +%T) ==="
  $PY gate1/g1_db_transplant.py --src "$G1/${TAG}_colmap391.db" --dst "$G1/${TAG}_colmap410.db" \
      --schema-ref "$G1/schema410.db" --priors-csv "$G1/${TAG}/01_rtk_audit.csv"
done
for TAG in A B; do
  echo "=== routes $TAG $(date +%T) ==="
  bash gate1/g1_routes_410.sh "$TAG"
done
echo "ALL_ROUTES_DONE $(date +%T)"
