#!/usr/bin/env python3
"""g1_db_transplant.py — 把 COLMAP 3.9.1 建的特征库移植成 4.1.0 结构并注入 RTK pose priors。

背景：5090 只有 COLMAP 3.9.1 CUDA 版（提特征/匹配快），labwire 的 4.1.0 才有
pose_prior_mapper / global_mapper；4.1 库结构新增 rigs/frames/frame_data/pose_priors。
本脚本：
  1) 按 schema410.db 的 DDL 建新库（框架表从 schema410 原样拷贝）；
  2) 原样搬 cameras/images(keypoint 等所有 BLOB)/keypoints/descriptors/matches/two_view_geometries；
     images 表丢掉 3.9 的 prior_qw..prior_tz 列（4.1 已弃用）；
  3) 为每张图建 frames/frame_data（frame_id=i, data_id=i, sensor_id=camera_id, sensor_type=0）；
  4) 按 prior CSV（g1_step1 的 01_rtk_audit.csv，xmp_lat/lon/alt_abs）注入 pose_priors：
     position=3d (lat,lon,alt 度数)，covariance=diag(sx^2,sy^2,sz^2) 9d，gravity=[0,0,1]，coordinate_system=0。
用法：
  python g1_db_transplant.py --src probe_391.db --dst probe_410.db \
      --schema-ref schema410.db --priors-csv A/01_rtk_audit.csv --cov-std 0.02,0.02,0.03
"""
import argparse
import csv
import os
import sqlite3
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gate0"))
from run_meta import collect, save  # noqa: E402

COPY_TABLES = ["cameras", "images", "keypoints", "descriptors", "matches", "two_view_geometries"]
IMG_COLS_41 = ["image_id", "name", "camera_id"]


def create_schema(dst, schema_ref):
    con = sqlite3.connect(dst)
    ref = sqlite3.connect(schema_ref)
    for (name, sql) in ref.execute("select name, sql from sqlite_master where type='table' and sql is not null"):
        if name.startswith("sqlite_"):
            continue  # 内部表不能手动建
        con.execute(sql)
    for (sql,) in ref.execute("select sql from sqlite_master where type='index' and sql is not null"):
        con.execute(sql)
    # rigs/rig_sensors 行也原样拷（单相机单 rig）
    rs = ref.execute("select * from rig_sensors").fetchall()
    for r in rs:
        con.execute("insert into rig_sensors values (?,?,?,?)", r)
    rgs = ref.execute("select * from rigs").fetchall()
    for r in rgs:
        con.execute("insert into rigs values (?,?,?)", r)
    ref.close()
    con.commit()
    return con


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--schema-ref", required=True, help="4.1.0 结构参考库（由 feature_extractor 建的空库）")
    ap.add_argument("--priors-csv", required=True, help="01_rtk_audit.csv（含 xmp_lat/xmp_lon/xmp_alt_abs）")
    ap.add_argument("--cov-std", default="0.02,0.02,0.03", help="米制位置先验 1σ")
    args = ap.parse_args()
    meta = collect("g1_db_transplant", extra={"args": vars(args)})
    sx, sy, sz = [float(v) for v in args.cov_std.split(",")]
    cov = [sx * sx, 0, 0, 0, sy * sy, 0, 0, 0, sz * sz]
    if os.path.exists(args.dst):
        os.remove(args.dst)
    priors = {}
    with open(args.priors_csv) as f:
        for r in csv.DictReader(f):
            if r.get("xmp_lat"):
                key = os.path.basename(r["file"])  # 库内 image name 只有文件名
                priors[key] = (float(r["xmp_lat"]), float(r["xmp_lon"]), float(r["xmp_alt_abs"]))
    con = create_schema(args.dst, args.schema_ref)
    src = sqlite3.connect(args.src)
    n = {}
    # cameras/images/keypoints/descriptors/matches/tvg
    cams = src.execute("select * from cameras").fetchall()
    for c in cams:
        con.execute("insert into cameras values (?,?,?,?,?,?)", c)
    n["cameras"] = len(cams)
    imgs = src.execute("select image_id, name, camera_id from images").fetchall()
    for iid, name, cid in imgs:
        con.execute("insert into images (image_id, name, camera_id) values (?,?,?)", (iid, name, cid))
        con.execute("insert into frames (frame_id, rig_id) values (?,1)", (iid,))
        con.execute("insert into frame_data (frame_id, data_id, sensor_id, sensor_type) values (?,?,1,0)", (iid, iid))
        if name in priors:
            lat, lon, alt = priors[name]
            pos = struct.pack("<3d", lat, lon, alt)
            covb = struct.pack("<9d", *cov)
            grav = struct.pack("<3d", 0.0, 0.0, 1.0)
            con.execute("insert into pose_priors (pose_prior_id, corr_data_id, corr_sensor_id, corr_sensor_type, position, position_covariance, gravity, coordinate_system) values (?,?,?,?,?,?,?,0)",
                        (iid, iid, 1, 0, pos, covb, grav))
    n["images"] = len(imgs)
    for t in COPY_TABLES[2:]:
        src_cols = [d[1] for d in src.execute(f"PRAGMA table_info({t})")]
        dst_cols = [d[1] for d in con.execute(f"PRAGMA table_info({t})")]
        use = [c for c in src_cols if c in dst_cols]
        missing = [c for c in dst_cols if c not in use and c not in ("image_id",)]
        if t == "descriptors" and "type" in missing:
            missing.remove("type")
            add_type = True
        else:
            add_type = False
        rows = src.execute(f"select {','.join(use)} from {t}").fetchall()
        out_cols = use + (["type"] if add_type else [])
        ph = ",".join("?" * len(out_cols))
        for r in rows:
            vals = list(r) + ([0] if add_type else [])
            con.execute(f"insert into {t} ({','.join(out_cols)}) values ({ph})", vals)
        n[t] = len(rows)
    src.close()
    con.commit()
    got = con.execute("select count(*) from pose_priors").fetchone()[0]
    n["pose_priors_injected"] = got
    con.close()
    meta["counts"] = n
    meta["cov_std"] = [sx, sy, sz]
    save(meta, os.path.join(os.path.dirname(args.dst), "run_meta_db_transplant.json"))
    print(f"[transplant] {n} -> {args.dst}", flush=True)


if __name__ == "__main__":
    main()
