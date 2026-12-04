#!/usr/bin/env bash
# Gate1 Step2/3 — 5090 WSL twin：COLMAP 3.9.1 CUDA 特征提取 + 空间邻近匹配。
# 用法: g1_extract_match_5090.sh <A|B>   （输入清单 /mnt/d/guomingqi/3D-Scene-Construct/gate1/<tag>_image_list.txt）
# 产物: /mnt/d/guomingqi/3D-Scene-Construct/gate1/<tag>_colmap391/{smoke.db,extract.log,match.log,db_stats.json}
set -uo pipefail
TAG="${1:?usage: g1_extract_match_5090.sh A|B}"
BASE=/mnt/d/guomingqi/3D-Scene-Construct/gate1
LIST="$BASE/${TAG}_image_list.txt"
WORK=/home/twin/gate1/$TAG
DB="$BASE/${TAG}_colmap391.db"
COLMAP=/opt/twin/colmap_gpu/bin/colmap
PY=/opt/twin/envs/twin/bin/python
mkdir -p "$BASE" "$WORK/images"
rm -f "$DB"
# 建软链（清单是相对照片根目录的路径）
while IFS= read -r rel; do
  [ -z "$rel" ] && continue
  src="/home/twin/data/photos/$rel"
  name="$(basename "$rel")"
  [ -e "$src" ] || { echo "MISS: $rel"; continue; }
  ln -sf "$src" "$WORK/images/$name"
done < "$LIST"
N_LINK=$(ls "$WORK/images" | wc -l)
echo "linked images: $N_LINK / $(grep -c . "$LIST")"
T0=$(date +%s)
"$COLMAP" feature_extractor \
  --database_path "$DB" \
  --image_path "$WORK/images" \
  --ImageReader.camera_model OPENCV \
  --ImageReader.single_camera 1 \
  --SiftExtraction.use_gpu 1 \
  --SiftExtraction.max_image_size 3200 \
  --SiftExtraction.max_num_features 8000 \
  > "$BASE/${TAG}_extract.log" 2>&1
RC1=$?; T1=$(date +%s)
echo "feature_extractor rc=$RC1 ($((T1-T0))s)"
T0=$(date +%s)
"$COLMAP" spatial_matcher \
  --database_path "$DB" \
  --SiftMatching.use_gpu 1 \
  --SpatialMatching.max_num_neighbors 80 \
  --SpatialMatching.max_distance 300 \
  > "$BASE/${TAG}_match.log" 2>&1
RC2=$?; T1=$(date +%s)
echo "spatial_matcher rc=$RC2 ($((T1-T0))s)"
"$PY" - <<PYEOF
import sqlite3, json, time
db = "$DB"
con = sqlite3.connect(db)
stats = {
  "region": "$TAG", "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
  "n_images": con.execute("select count(*) from images").fetchone()[0],
  "n_keypoints_rows": con.execute("select count(*) from keypoints").fetchone()[0],
  "kp_per_image_min": con.execute("select min(rows) from keypoints").fetchone()[0],
  "kp_per_image_median": con.execute("select rows from keypoints order by rows limit 1 offset (select count(*)/2 from keypoints)").fetchone()[0],
  "n_matches_pairs": con.execute("select count(*) from matches where rows>0").fetchone()[0],
  "n_matches_total_inliers": con.execute("select sum(rows) from matches where rows>0").fetchone()[0],
  "n_tvg_pairs": con.execute("select count(*) from two_view_geometries where rows>0").fetchone()[0],
  "feature_extractor_rc": $RC1, "spatial_matcher_rc": $RC2,
}
try:
    stats["img_db_names_sample"] = [r[0] for r in con.execute("select name from images limit 3")]
except Exception as e:
    stats["err"] = str(e)
con.close()
json.dump(stats, open("$BASE/${TAG}_db_stats.json", "w"), ensure_ascii=False, indent=2)
print(json.dumps(stats, ensure_ascii=False, indent=2))
PYEOF
echo "STEP23_DONE $TAG"
