#!/usr/bin/env bash
# Gate0 冒烟 (b) — 5090 WSL twin：/opt/twin/colmap_gpu/bin/colmap (3.9.1 CUDA)
# 在 RTX 5090 (sm_120) 上对 2 张图跑通 CUDA feature_extractor。
# 产出：/tmp/smoke_test/smoke_b_result.json + smoke_b_colmap.log
set -uo pipefail
SMOKE=/tmp/smoke_test
mkdir -p "$SMOKE/images_b" "$SMOKE/colmap_b"
COLMAP=/opt/twin/colmap_gpu/bin/colmap
PY=/opt/twin/envs/twin/bin/python
REPO_5090=/mnt/d/guomingqi/3D-Scene-Construct

"$PY" - <<'PYEOF'
import cv2, glob, json, os
srcs = sorted(glob.glob("/home/twin/data/photos/DJI_202607300833_001_溧水/DJI_*_000[12].JPG"))[:2]
if len(srcs) < 2:
    srcs = sorted(glob.glob("/home/twin/data/photos/DJI_*/DJI_*.JPG"))[:2]
info = []
for i, s in enumerate(srcs):
    img = cv2.imread(s)
    h, w = img.shape[:2]
    scale = 3200.0 / max(h, w)
    img = cv2.resize(img, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_AREA)
    dst = f"/tmp/smoke_test/images_b/smoke_{i:02d}.jpg"
    cv2.imwrite(dst, img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    info.append({"src": s, "dst": dst, "size": [img.shape[1], img.shape[0]]})
json.dump({"images": info}, open("/tmp/smoke_test/smoke_b_images.json", "w"), ensure_ascii=False, indent=2)
print("prepared", len(info), "images")
PYEOF

T0=$(date +%s)
"$COLMAP" feature_extractor \
  --database_path "$SMOKE/colmap_b/smoke.db" \
  --image_path "$SMOKE/images_b" \
  --ImageReader.camera_model OPENCV \
  --ImageReader.single_camera 1 \
  --ImageReader.mask_path "" \
  --SiftExtraction.use_gpu 1 \
  --SiftExtraction.max_image_size 3200 \
  --SiftExtraction.max_num_features 8000 \
  > "$SMOKE/smoke_b_colmap.log" 2>&1
RC=$?
T1=$(date +%s)
FEAT_RC=$RC
FEAT_SEC=$((T1-T0))

MATCH_RC=""
MATCH_SEC=""
if [ "$FEAT_RC" -eq 0 ]; then
  T0=$(date +%s)
  "$COLMAP" exhaustive_matcher \
    --database_path "$SMOKE/colmap_b/smoke.db" \
    --SiftMatching.use_gpu 1 \
    > "$SMOKE/smoke_b_match.log" 2>&1
  MATCH_RC=$?
  T1=$(date +%s)
  MATCH_SEC=$((T1-T0))
fi

"$PY" - <<'PYEOF'
import json, os, sqlite3, subprocess, time
def colmap_ver():
    try:
        o = subprocess.run(["/opt/twin/colmap_gpu/bin/colmap", "-h"], capture_output=True, text=True, timeout=30)
        first = (o.stdout or o.stderr).strip().splitlines()[0]
        return first
    except Exception as e:
        return f"ERROR {e}"
db = "/tmp/smoke_test/colmap_b/smoke.db"
stats = {}
if os.path.exists(db):
    con = sqlite3.connect(db)
    stats = {
        "n_images": con.execute("select count(*) from images").fetchone()[0],
        "n_keypoints_rows": con.execute("select count(*) from keypoints").fetchone()[0],
        "kp_per_image": [r[0] for r in con.execute("select rows from keypoints").fetchall()],
        "n_descriptors": con.execute("select count(*) from descriptors").fetchone()[0],
        "n_matches_rows": con.execute("select count(*) from matches").fetchone()[0],
    }
    con.close()
else:
    stats = {"error": "db not created"}
imgs = json.load(open("/tmp/smoke_test/smoke_b_images.json"))
log_tail = open("/tmp/smoke_test/smoke_b_colmap.log").read()[-1500:] if os.path.exists("/tmp/smoke_test/smoke_b_colmap.log") else ""
match_log_tail = open("/tmp/smoke_test/smoke_b_match.log").read()[-800:] if os.path.exists("/tmp/smoke_test/smoke_b_match.log") else ""
out = {
    "colmap_version": colmap_ver(),
    "images": imgs,
    "feature_extractor": {"returncode": None, "seconds": None},
    "db_stats": stats,
    "log_tail": log_tail,
    "match_log_tail": match_log_tail,
    "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}
json.dump(out, open("/tmp/smoke_test/smoke_b_result.json", "w"), ensure_ascii=False, indent=2)
print("smoke_b_result.json written; db_stats:", stats)
PYEOF
# 把 returncode/耗时 回填进 json（python 无法直接拿到 bash 变量，用 sed）
sed -i "s/\"feature_extractor\": {\"returncode\": null, \"seconds\": null}/\"feature_extractor\": {\"returncode\": ${FEAT_RC}, \"seconds\": ${FEAT_SEC}, \"matcher_returncode\": ${MATCH_RC:-null}, \"matcher_seconds\": ${MATCH_SEC:-null}}/" "$SMOKE/smoke_b_result.json"
echo "smoke_b done rc=$FEAT_RC (${FEAT_SEC}s) match_rc=${MATCH_RC:-NA} (${MATCH_SEC:-NA}s)"
