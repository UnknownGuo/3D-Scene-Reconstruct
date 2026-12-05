#!/usr/bin/env python3
"""Gate1 Step5 — 独立检查点精度对照。

对照基准（严防擦边远楼）：
  基准1 既有局部 COLMAP：仅用中心真正落在区内的楼（A: 3,8；B: 19,27,29,45,49），
         与 prior_cams_all.pkl 一并对照同一照片的相机中心；
  基准2 frozen/control_points_obs.json：控制点 3D 局部坐标 + 多张照片像素观测，
         投影进我们的相机（控制点从未参与空三，是独立检查点）；
  基准3 5090 LiDAR：相机对地表高程残差 + 三角化点对 LiDAR 表面距离。
坐标链：COLMAP 模型帧 -> 冻结局部系 = Kabsch 刚体（6DOF，尺度固定 1，用全部注册相机
         的 RTK 先验估计；该步只补全坐标链，不拟合任何独立检查点）。
输出：05_sfm_benchmark.csv + 05_sfm_benchmark.json + run_meta_step5.json
"""
import argparse
import csv
import json
import os
import pickle
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gate0"))
from run_meta import collect, save  # noqa: E402
from g1_model_io import read_cameras_bin, read_images_bin, read_points3D_bin, qvec2rotmat, camera_centers  # noqa: E402

G1 = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/sfm_branch/gate1"
JZ_DIR = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_建筑孪生v7/poses"
CP_JSON = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city/输出/旧版/frozen/control_points_obs.json"
REGIONS = {
    "A": {"blocks": [(8, 3), (8, 4), (8, 5), (9, 4)], "core_buildings": ["3", "8"]},
    "B": {"blocks": [(4, 4), (5, 3), (5, 4), (5, 5)], "core_buildings": ["19", "27", "29", "45", "49"]},
}
BLOCK_BBOX = lambda c, r: (100 * c - 582.7, 100 * r - 461.6, 100 * c - 482.7, 100 * r - 361.6)


def project_opencv(C, R, K3, dist, xyz):
    x = R @ (xyz - C)
    z = x[2]
    if z <= 1e-6:
        return None
    xn, yn = x[0] / z, x[1] / z
    r2 = xn * xn + yn * yn
    r4 = r2 * r2
    k1, k2, p1, p2 = dist[4], dist[5], dist[6], dist[7]
    rad = 1 + k1 * r2 + k2 * r4
    xd = xn * rad + 2 * p1 * xn * yn + p2 * (r2 + 2 * xn * xn)
    yd = yn * rad + p1 * (r2 + 2 * yn * yn) + 2 * p2 * xn * yn
    u = K3[0, 0] * xd + K3[0, 2]
    v = K3[1, 1] * yd + K3[1, 2]
    return np.array([u, v])


def kabsch(M, P):
    """标准 Umeyama（尺度固定 1）：H=(P-mP).T@(M-mM)，R=U diag(1,1,d) Vt，d=det(R)。"""
    Mc, Pc = M - M.mean(0), P - P.mean(0)
    H = Pc.T @ Mc
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = U @ np.diag([1, 1, d]) @ Vt
    t = P.mean(0) - R @ M.mean(0)
    return R, t


def pct(a, q):
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return ""
    return round(float(np.percentile(a, q)), 3)


def camera_prior_residual(C_model, priors):
    names = [n for n in C_model if n in priors]
    if len(names) < 3:
        return None, None, None
    M = np.array([C_model[n] for n in names])
    P = np.array([priors[n] for n in names])
    R, t = kabsch(M, P)
    ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    res = np.linalg.norm((R @ M.T).T + t - P, axis=1)
    return (R, t), (ang, t), res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regions", default="A,B")
    ap.add_argument("--lidar", default="", help="本区 LiDAR ply 目录（空则跳过基准3）")
    args = ap.parse_args()
    meta = collect("g1_benchmark", extra={"args": vars(args)})
    rows = []
    detail = {}
    # prior positions（按 basename）
    prior = pickle.load(open("/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_建筑孪生v7/poses/prior_cams_all.pkl", "rb"))
    priors_all = {e["file"].split("/")[-1]: np.array(e["C"]) for e in prior}
    cp = json.load(open(CP_JSON))
    # 每张图属于哪个 region（audit csv；同名照片可同属两区的缓冲带）
    region_of = {}
    n_db_of = {}
    for tag in REGIONS:
        n_db_of[tag] = 0
        with open(os.path.join(G1, tag, "01_rtk_audit.csv")) as f:
            for r in csv.DictReader(f):
                if r["in_sfm"] == "1":
                    n_db_of[tag] += 1
                    region_of.setdefault(r["file"].split("/")[-1], set()).add(tag)
    lidar_cache = None
    if args.lidar:
        import glob as _g
        lidar_cache = {}
        for fp in sorted(_g.glob(os.path.join(args.lidar, "*.npy"))) + sorted(_g.glob(os.path.join(args.lidar, "*.ply"))):
            if fp.endswith(".npy"):
                xyz = np.load(fp).astype(np.float64)
            else:
                with open(fp, "rb") as f:
                    h = b""
                    while b"end_header" not in h:
                        h += f.readline()
                    nv = int([l for l in h.split(b"\n") if b"element vertex" in l][0].split()[-1])
                    hl = len(h)
                mm = np.memmap(fp, dtype=np.uint8, mode="r", offset=hl, shape=(nv, 15))
                xyz = mm[:, :12].copy().view(np.float32).reshape(-1, 3)
            lidar_cache[os.path.basename(fp)] = xyz
        print(f"lidar clouds loaded: {len(lidar_cache)}, total pts {sum(len(v) for v in lidar_cache.values())}", flush=True)

    for tag in args.regions.split(","):
        detail[tag] = {}
        for route, dirname in (("prior", f"out{tag}_prior"), ("global", f"out{tag}_global")):
            mdir = os.path.join(G1, dirname, "0")
            if not os.path.exists(os.path.join(mdir, "images.bin")):
                continue
            C_m, imgs = camera_centers(mdir)
            cams = read_cameras_bin(os.path.join(mdir, "cameras.bin"))
            pts3d = read_points3D_bin(os.path.join(mdir, "points3D.bin"))
            n_db = n_db_of[tag]
            # 坐标链对齐
            sub = {n: c for n, c in C_m.items() if n in priors_all}
            (R, t), (ang, trans), res = camera_prior_residual(C_m, priors_all)
            d = {}
            d["region"], d["route"] = tag, route
            d["n_images_db"] = n_db
            d["n_reg"] = len(C_m)
            d["reg_rate"] = round(len(C_m) / max(n_db, 1), 4)
            d["n_points3D"] = len(pts3d)
            d["chain_rot_deg"] = round(float(ang), 3)
            d["chain_trans"] = [round(float(x), 2) for x in trans]
            d["cam_vs_rtk_P50_m"] = pct(res, 50)
            d["cam_vs_rtk_P90_m"] = pct(res, 90)
            # 内部重投影误差（三角化点对其观测像素）
            K = cams[1]["params"]
            dist = K
            K3 = np.array([[K[0], 0, K[2]], [0, K[1], K[3]], [0, 0, 1]])
            errs = []
            for iid, im in imgs.items():
                Rcam = qvec2rotmat(im["qvec"])
                Ccam = -Rcam.T @ im["tvec"]
                for (x, y, p3) in im["points2D"]:
                    if p3 < 0 or p3 not in pts3d:
                        continue
                    uv = project_opencv(Ccam, Rcam, K3, dist, pts3d[p3]["xyz"])
                    if uv is not None:
                        errs.append(np.hypot(uv[0] - x, uv[1] - y))
            d["reproj_P50_px"] = pct(errs, 50)
            d["reproj_P90_px"] = pct(errs, 90)
            # 基准1：核心楼 + prior 的同照片相机中心差
            C_local = {n: R @ c + t for n, c in C_m.items()}
            for bid in REGIONS[tag]["core_buildings"]:
                pk = os.path.join(JZ_DIR, f"colmap_jianzhu_{bid}", "cams_all.pkl")
                if not os.path.exists(pk):
                    continue
                jc = pickle.load(open(pk, "rb"))
                diffs = []
                for e in jc:
                    nm = e["file"].split("/")[-1]
                    if nm in C_local:
                        diffs.append(float(np.linalg.norm(C_local[nm] - e["C"])))
                d[f"jz{bid}_n_common"] = len(diffs)
                d[f"jz{bid}_P50_m"] = pct(diffs, 50)
                d[f"jz{bid}_P90_m"] = pct(diffs, 90)
            # prior_cams 对照（同子集、对齐后）—— 诊断（先验已进坐标链）
            diffs = [float(np.linalg.norm(c - priors_all[n])) for n, c in C_local.items() if n in priors_all]
            d["priorpos_P50_m"] = pct(diffs, 50)
            d["priorpos_P90_m"] = pct(diffs, 90)
            # 基准2：控制点重投影（独立检查点，从未进空三）
            cp_errs = []
            obs_used = 0
            name2im = {im["name"]: im for im in imgs.values()}
            for ob in cp["observations"]:
                nm = ob["photo"].split("/")[-1]
                if nm not in C_local or tag not in region_of.get(nm, set()):
                    continue
                im = name2im.get(nm)
                if im is None:
                    continue
                xyz = np.array(cp["control_points"][ob["cp"]])
                Rcam0 = qvec2rotmat(im["qvec"])
                Ccam0 = -Rcam0.T @ im["tvec"]
                Rcam = Rcam0 @ R.T        # 正确合成：x_cam=Rm R^T x_local+…
                Ccam = R @ Ccam0 + t
                uv = project_opencv(Ccam, Rcam, K3, dist, xyz)
                if uv is None:
                    continue
                obs_used += 1
                cp_errs.append(np.hypot(uv[0] - ob["pixel"][0], uv[1] - ob["pixel"][1]))
            d["cp_obs_used"] = obs_used
            d["cp_reproj_P50_px"] = pct(cp_errs, 50)
            d["cp_reproj_P90_px"] = pct(cp_errs, 90)
            # 基准3：LiDAR
            if lidar_cache:
                # 区 bbox
                bx0, by0 = 1e9, 1e9
                bx1, by1 = -1e9, -1e9
                for c, r in REGIONS[tag]["blocks"]:
                    x0, y0, x1, y1 = BLOCK_BBOX(c, r)
                    bx0, by0, bx1, by1 = min(bx0, x0), min(by0, y0), max(bx1, x1), max(by1, y1)
                sel = [v for v in lidar_cache.values()
                       if v[:, 0].min() <= bx1 + 50 and v[:, 0].max() >= bx0 - 50
                       and v[:, 1].min() <= by1 + 50 and v[:, 1].max() >= by0 - 50]
                if sel:
                    L = np.vstack(sel)
                    # 2m 网格索引，避免 O(N*M) 暴力最近邻
                    cell = 2.0
                    gx = np.floor(L[:, 0] / cell).astype(np.int64)
                    gy = np.floor(L[:, 1] / cell).astype(np.int64)
                    from collections import defaultdict
                    grid = defaultdict(list)
                    for i in range(len(L)):
                        grid[(int(gx[i]), int(gy[i]))].append(i)
                    grid = {k: np.array(v) for k, v in grid.items()}
                    dh = []
                    for n, c in C_local.items():
                        ci, cj = int(np.floor(c[0] / cell)), int(np.floor(c[1] / cell))
                        cand = []
                        for di in (-1, 0, 1):
                            for dj in (-1, 0, 1):
                                cand.append(grid.get((ci + di, cj + dj)))
                        cand = [a for a in cand if a is not None]
                        if not cand:
                            continue
                        idx = np.concatenate(cand)
                        d2 = (L[idx, 0] - c[0]) ** 2 + (L[idx, 1] - c[1]) ** 2
                        j = int(np.argmin(d2))
                        if d2[j] < 4.0:  # 水平 2m 内
                            dh.append(c[2] - L[idx[j], 2])
                    d["lidar_cams_height_P50_m"] = pct(dh, 50)
                    d["lidar_cams_height_P90_m"] = pct(dh, 90)
                    d["lidar_pts_used"] = len(L)
                    # 三角化点 vs LiDAR 表面距离（抽样 3000 点，网格最近邻）
                    if len(pts3d) > 0:
                        keys = list(pts3d.keys())
                        rng = np.random.default_rng(0)
                        sample_keys = [keys[i] for i in rng.choice(len(keys), min(3000, len(keys)), replace=False)]
                        pd = []
                        for k in sample_keys:
                            p3 = R @ pts3d[k]["xyz"] + t  # 坐标链变换到局部系
                            ci, cj = int(np.floor(p3[0] / cell)), int(np.floor(p3[1] / cell))
                            cand = []
                            for di in (-1, 0, 1):
                                for dj in (-1, 0, 1):
                                    cand.append(grid.get((ci + di, cj + dj)))
                            cand = [a for a in cand if a is not None]
                            if not cand:
                                continue
                            idx = np.concatenate(cand)
                            dd = np.linalg.norm(L[idx] - p3, axis=1)
                            pd.append(float(dd.min()))
                        d["lidar_pts3D_dist_P50_m"] = pct(pd, 50)
                        d["lidar_pts3D_dist_P90_m"] = pct(pd, 90)
                        arr = np.array(pd)
                        d["lidar_pts3D_support_ratio_0p5m"] = round(float((arr <= 0.5).mean()), 3)
                        d["lidar_pts3D_support_ratio_2m"] = round(float((arr <= 2.0).mean()), 3)
                        d["lidar_pts3D_sampled"] = len(arr)
            rows.append(d)
            detail[tag][route] = d
            print(json.dumps(d, ensure_ascii=False), flush=True)
    # CSV + JSON（Python 直接写）
    keys = sorted({k for r in rows for k in r})
    with open(os.path.join(G1, "05_sfm_benchmark.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)
    meta["benchmark"] = detail
    save(meta, os.path.join(G1, "run_meta_step5.json"))
    print("[done] benchmark ->", os.path.join(G1, "05_sfm_benchmark.csv"), flush=True)


if __name__ == "__main__":
    main()
