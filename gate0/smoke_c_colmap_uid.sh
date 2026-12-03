#!/usr/bin/env bash
# Gate0 冒烟 (c1) — labwire：lab-colmap (COLMAP 4.1.0 CPU Docker) 写宿主机文件的 UID 属主测试。
# 注意：lab-colmap 只挂载 cwd、/home/guo/data、/home/guo/data3，/tmp 未挂载——
# Docker 内写到 /tmp 的文件宿主机不可见，故测试在 data3 的产物目录下做。
set -uo pipefail
SMOKE_DIR="/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/sfm_branch/_smoke_uid"
mkdir -p "$SMOKE_DIR/images"
PHOTOS=(/home/guo/data3/dji_data/溧水/倾斜摄影/小区/DJI_202607300833_001_溧水/DJI_20260730084122_0001.JPG
        /home/guo/data3/dji_data/溧水/倾斜摄影/小区/DJI_202607300833_001_溧水/DJI_20260730084123_0002.JPG)
cp "${PHOTOS[0]}" "$SMOKE_DIR/images/a.jpg"
cp "${PHOTOS[1]}" "$SMOKE_DIR/images/b.jpg"
T0=$(date +%s)
cd "$SMOKE_DIR"
/home/guo/bin/lab-colmap colmap feature_extractor \
  --database_path ./uid_test.db \
  --image_path ./images \
  --ImageReader.camera_model OPENCV \
  --ImageReader.single_camera 1 \
  --FeatureExtraction.use_gpu 0 \
  --FeatureExtraction.max_image_size 3200 \
  > "$SMOKE_DIR/smoke_c_colmap.log" 2>&1
RC=$?
T1=$(date +%s)
SEC=$((T1-T0))
{
  echo "host_uid_gid: $(id -u):$(id -g) ($(id -un):$(id -gn))"
  echo "colmap_returncode: $RC  seconds: $SEC"
  echo "--- ownership of files created by container ---"
  stat -c '%u %U %g %G %n' "$SMOKE_DIR/uid_test.db" "$SMOKE_DIR/images/a.db" 2>/dev/null
  find "$SMOKE_DIR" -maxdepth 2 -newer "$SMOKE_DIR/images/a.jpg" -type f 2>/dev/null | head -10 | \
    xargs -r stat -c '%u %U %g %G %n'
  echo "--- log tail ---"
  tail -n 12 "$SMOKE_DIR/smoke_c_colmap.log"
} > "$SMOKE_DIR/smoke_c_uid_report.txt" 2>&1
cat "$SMOKE_DIR/smoke_c_uid_report.txt"
echo "smoke_c_colmap_uid done rc=$RC"
