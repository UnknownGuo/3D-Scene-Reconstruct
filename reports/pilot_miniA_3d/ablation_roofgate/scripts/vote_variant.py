#!/usr/bin/env python3
"""Variant vote for the mini-A roof-gate audit (roofgate C/D) + sparse vote dump.

Copy of pipeline/gate3_vote.py (HEAD 3b9fc1b) with behaviour-preserving knobs.
Default environment (no knobs set) reproduces pipeline/gate3_vote.py byte for byte.

Env knobs (all default to the shipped behaviour):
  GATE_ANY_CLASSES        comma list of labels that accept BOTH horizontal and
                          vertical faces (i.e. no normal gate). Default: empty.
  SMOOTH_ROUNDS           int, default 2 (baseline).
  MIN_CLASS_FRAMES        int, default 0 = off. Faces whose final label is in
                          MIN_CLASS_FRAMES_CLASSES and whose class_view_count is
                          below this value are demoted to unknown(0).
  MIN_CLASS_FRAMES_CLASSES  comma list; default the six small classes named in
                          docs/20261210-commnets.md.
  MIN_FRAMES_MODE         post (default) | pre | both.  pre = demote right after
                          argmax, before smoothing; post = demote on final
                          labels; both = run pre then post.
  SPARSE_OUT              directory; if set, write sparse per-(frame,face,class)
                          vote records there (vote_sparse.npz).

Outputs: identical to gate3_vote.py, plus (if demotion ran) an extra
`demoted_class_id` array inside the attributes npz.
"""
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter

import numpy as np
import open3d as o3d
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_config  # noqa: E402

CFG = load_config()
PROJECT = CFG["project"]
PATHS = CFG["paths"]
VCFG = CFG["gate3"]["vote"]
GATE = os.environ.get("GATE_DIR", PROJECT["stage1_sem"])
TERRA = os.environ.get("TERRA_DIR", PROJECT["terra_dir"])
OUT = os.environ.get("VOTE_OUT", PATHS["pilot_vote"])
SEG = os.environ.get("SEG_OUT", PATHS["pilot_seg"])
D0 = float(VCFG["d0"])
RAY_W, RAY_H = int(VCFG["ray_w"]), int(VCFG["ray_h"])
HOLE_MARGIN = float(os.environ.get("HOLE_MARGIN", VCFG["hole_margin"]))
HOLE_VOX = float(os.environ.get("HOLE_VOX", VCFG["hole_vox"]))
HOLE_MAX_PER_FRAME = int(os.environ.get("HOLE_MAX_PER_FRAME", VCFG["hole_max_per_frame"]))
HOLE_MIN_FRAMES = int(os.environ.get("HOLE_MIN_FRAMES", VCFG["hole_min_frames"]))
OBS_MIN_VIEWS = int(VCFG["observed_min_views"])
OBS_MIN_CLASS_VIEWS = int(VCFG["observed_min_class_views"])

HORIZ_CLASSES = set(VCFG["horizontal_classes"])
VERT_CLASSES = set(VCFG["vertical_classes"])
HGT = float(VCFG["horizontal_abs_nz_gt"])
VLT = float(VCFG["vertical_abs_nz_lt"])

# ---- variant knobs (defaults keep baseline behaviour) ----
ANY_CLASSES = set(x for x in os.environ.get("GATE_ANY_CLASSES", "").split(",") if x)
# C2: 类在“竖直面”上照旧放行；在水平/斜面上只有在“高出局部地面 >= MIN_M”时才放行
HEIGHT_CLASSES = set(x for x in os.environ.get("GATE_HEIGHT_CLASSES", "").split(",") if x)
HEIGHT_MIN_M = float(os.environ.get("GATE_HEIGHT_MIN_M", "20.0"))
GROUND_CELL_M = float(os.environ.get("GROUND_CELL_M", "2.0"))
SMOOTH_ROUNDS = int(os.environ.get("SMOOTH_ROUNDS", "2"))
MIN_CLASS_FRAMES = int(os.environ.get("MIN_CLASS_FRAMES", "0"))
MIN_CLASS_FRAMES_CLASSES = set(x for x in os.environ.get(
    "MIN_CLASS_FRAMES_CLASSES",
    "car,pedestrian_bridge,traffic_utility_pole,street_lamp,"
    "metal_fence_railing,construction_site_fence").split(",") if x)
MIN_FRAMES_MODE = os.environ.get("MIN_FRAMES_MODE", "post")
SPARSE_OUT = os.environ.get("SPARSE_OUT", "")
assert MIN_FRAMES_MODE in ("pre", "post", "both")
ZREL = None  # set in main(): face-centre z minus local ground height


def normal_ok(cls, nz, zrel=None):
    """nz 为面法线的 z 分量（绝对值使用）；zrel 为该面高出局部地面的米数。"""
    if cls in ANY_CLASSES:
        return np.ones_like(nz, dtype=bool)
    if cls in HEIGHT_CLASSES:
        # 竖直面与基线一致；非竖直面要求高出局部地面
        return (np.abs(nz) < VLT) | ((zrel >= HEIGHT_MIN_M) if zrel is not None
                                    else np.zeros_like(nz, dtype=bool))
    if cls in HORIZ_CLASSES:
        return np.abs(nz) > HGT
    if cls in VERT_CLASSES:
        return np.abs(nz) < VLT
    return np.ones_like(nz, dtype=bool)


def lean_obj(path):
    """numpy 瘦解析器：内存占用 ~文件尺寸的 2 倍（trimesh 5.2.2 会膨胀 200+ 倍）。"""
    verts, faces = [], []
    with open(path, "r", errors="ignore") as f:
        for line in f:
            t = line[:2]
            if t == "v ":
                a = line.split()
                verts.append((float(a[1]), float(a[2]), float(a[3])))
            elif t == "f ":
                a = line.split()
                f0 = a[1].split("/")[0]
                f1 = a[2].split("/")[0]
                f2 = a[3].split("/")[0]
                faces.append((int(f0) - 1, int(f1) - 1, int(f2) - 1))
    V = np.asarray(verts, np.float32); del verts
    F = np.asarray(faces, np.int32); del faces
    return V, F


def face_adjacency_lean(F):
    """返回共享整条边的两个三角面 ID（不是顶点 ID）。"""
    if len(F) == 0:
        return np.zeros((0, 2), np.int32)
    nf = len(F)
    tri = np.tile(np.arange(nf, dtype=np.int64), 3)
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=0).astype(np.int64)
    e.sort(axis=1)
    key = e[:, 0] * (int(F.max()) + 1) + e[:, 1]
    order = np.argsort(key)
    key = key[order]; tri = tri[order]
    dup = np.where(np.diff(key) == 0)[0]
    a = tri[dup]; b = tri[dup + 1]
    ok = a != b
    return np.stack([a[ok], b[ok]], axis=1).astype(np.int32)


def load_region(tag):
    need = [l.split() for l in open(f"{GATE}/gate3/need_blocks.txt") if l.split()[0] == tag]
    blocks = [b[1] for b in need]
    V_list, F_list, adj_list = [], [], []
    off_v, off_f = 0, 0
    for b in blocks:
        Vb, Fb = lean_obj(f"{TERRA}/{b}/{b}.obj")
        V_list.append(Vb)
        F_list.append(Fb + off_v)
        if len(Fb) > 0:
            adj = face_adjacency_lean(Fb)
            if len(adj):
                adj_list.append(adj + off_f)
        off_v += len(Vb)
        off_f += len(Fb)
    V = np.vstack(V_list); del V_list
    F = np.vstack(F_list); del F_list
    adj_pairs = np.vstack(adj_list) if adj_list else np.zeros((0, 2), np.int32)
    del adj_list
    import gc; gc.collect()
    return blocks, V, F, adj_pairs.astype(np.int64)


def ray_dirs(K, D, Wd, H, scale):
    """用 cv2.undistortPoints 生成去畸变的相机系方向（+z 前向）。"""
    fx, fy, cx, cy = [float(K[i]) * scale for i in (0, 1, 2, 3)]
    Kmat = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], np.float64)
    Darr = np.asarray(D, np.float64) if D is not None and len(D) > 0 else np.zeros(4, np.float64)
    us = np.arange(Wd, dtype=np.float64); vs = np.arange(H, dtype=np.float64)
    uu, vv = np.meshgrid(us, vs)
    pts = np.stack([uu + 0.5, vv + 0.5], axis=-1).reshape(-1, 1, 2)
    und = cv2.undistortPoints(pts, Kmat, Darr).reshape(H, Wd, 2)
    dirs = np.stack([und[..., 0], und[..., 1], np.ones_like(und[..., 0])], axis=-1)
    return dirs


def group_agg(f, w, cs, dd, co, pix, Wd, frame_id, class_id, gate_rejected):
    """Aggregate per (face) for one class in one frame. Sorted by face id."""
    u = (pix % Wd).astype(np.int32)
    v = (pix // Wd).astype(np.int32)
    uf, inv = np.unique(f, return_inverse=True)
    n = len(uf)
    wsum = np.bincount(inv, weights=w, minlength=n)
    cnt = np.bincount(inv, minlength=n).astype(np.int32)
    csum = np.bincount(inv, weights=cs, minlength=n)
    dsum = np.bincount(inv, weights=dd, minlength=n)
    cosum = np.bincount(inv, weights=co, minlength=n)
    u0 = np.full(n, 1 << 15, np.int32); u1 = np.full(n, -1, np.int32)
    v0 = np.full(n, 1 << 15, np.int32); v1 = np.full(n, -1, np.int32)
    np.minimum.at(u0, inv, u); np.maximum.at(u1, inv, u)
    np.minimum.at(v0, inv, v); np.maximum.at(v1, inv, v)
    # representative pixel = highest-weight ray per face
    order = np.lexsort((-w, inv))
    first = np.ones(len(order), bool)
    first[1:] = inv[order][1:] != inv[order][:-1]
    rep = order[first]
    return {
        "frame_id": np.full(n, frame_id, np.uint16),
        "face_id": uf.astype(np.uint32),
        "class_id": np.full(n, class_id, np.uint8),
        "n_px": cnt.astype(np.uint16),
        "w_sum": wsum.astype(np.float32),
        "conf_mean": (csum / np.maximum(cnt, 1)).astype(np.float16),
        "dist_mean": (dsum / np.maximum(cnt, 1)).astype(np.float32),
        "cos_mean": (cosum / np.maximum(cnt, 1)).astype(np.float16),
        "u0": u0.astype(np.uint16), "u1": u1.astype(np.uint16),
        "v0": v0.astype(np.uint16), "v1": v1.astype(np.uint16),
        "u_rep": u[rep].astype(np.uint16), "v_rep": v[rep].astype(np.uint16),
        "gate_rejected": np.full(n, int(gate_rejected), np.uint8),
    }


def local_ground(fc, cell=2.0, radius_m=25.0):
    """局部地面高度：2 m 栅格面心 z 最小 → 空栅格邻居填充 → 3×3 中值 → 半径内最小值滤波。

    最小值滤波让楼顶/树冠内部的栅格取到周围真实地面的高度（区域性近似，不做 DEM 重建）。
    """
    x0, y0 = float(fc[:, 0].min()), float(fc[:, 1].min())
    nx = int(np.ceil((fc[:, 0].max() - x0) / cell)) + 1
    ny = int(np.ceil((fc[:, 1].max() - y0) / cell)) + 1
    ix = np.clip(((fc[:, 0] - x0) / cell).astype(int), 0, nx - 1)
    iy = np.clip(((fc[:, 1] - y0) / cell).astype(int), 0, ny - 1)
    g = np.full((nx, ny), np.inf)
    np.minimum.at(g, (ix, iy), fc[:, 2])
    valid = np.isfinite(g)
    for _ in range(4000):
        inv = ~np.isfinite(g)
        if not inv.any():
            break
        acc = np.zeros_like(g); cnt = np.zeros_like(g)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                sh = np.roll(np.roll(g, dx, 0), dy, 1)
                ok = np.isfinite(sh)
                acc[ok] += sh[ok]; cnt[ok] += 1
        upd = inv & (cnt > 0)
        if not upd.any():
            break
        g[upd] = acc[upd] / cnt[upd]
    # 3×3 中值去孤立噪点
    st = np.stack([np.roll(np.roll(g, dx, 0), dy, 1)
                   for dx in (-1, 0, 1) for dy in (-1, 0, 1)])
    g = np.median(st, axis=0)
    # 半径内最小值：把楼顶/树冠内部拉回周围地面高度
    r = max(1, int(round(radius_m / cell)))
    pad = np.pad(g, r, mode="edge")
    out = np.full_like(g, np.inf)
    for dx in range(-r, r + 1):
        for dy in range(-r, r + 1):
            out = np.minimum(out, pad[r + dx:r + dx + nx, r + dy:r + dy + ny])
    g = out
    info = dict(cell_m=cell, radius_m=radius_m, nx=int(nx), ny=int(ny),
                filled_cells=int((~valid).sum()),
                gmin=round(float(g.min()), 2), gmax=round(float(g.max()), 2),
                p1=round(float(np.percentile(g, 1)), 2), p50=round(float(np.percentile(g, 50)), 2),
                p99=round(float(np.percentile(g, 99)), 2),
                relief_p1_p99=round(float(np.percentile(g, 99) - np.percentile(g, 1)), 2))
    return g[ix, iy], info


def main():
    global ZREL
    t_all = time.time()
    os.makedirs(f"{OUT}/logs", exist_ok=True)
    poses = json.load(open(f"{GATE}/gate3/poses_local.json"))
    vocab = json.load(open(f"{GATE}/gate2/01_scene_vocab.json"))
    CLASSES = [c["label"] for c in vocab["classes"]]
    CID = {c: i + 1 for i, c in enumerate(CLASSES)}
    logf = open(f"{OUT}/logs/vote_progress.log", "a")

    def log(m):
        logf.write(m + "\n"); logf.flush()
        print(m, flush=True)

    log("=== vote variant started ===")
    log(f"knobs: ANY={sorted(ANY_CLASSES)} HEIGHT={sorted(HEIGHT_CLASSES)}"
        f"@{HEIGHT_MIN_M}m SMOOTH_ROUNDS={SMOOTH_ROUNDS} "
        f"MIN_CLASS_FRAMES={MIN_CLASS_FRAMES} mode={MIN_FRAMES_MODE} sparse={SPARSE_OUT or '-'}")
    for tag in os.environ.get("VOTE_REGIONS", "A,B").split(","):
        t0 = time.time()
        blocks, V, F, adj_pairs = load_region(tag)
        Nf = len(F)
        import gc; gc.collect()
        rss = 0
        with open("/proc/self/status") as f:
            rss = [l for l in f if l.startswith("VmRSS")][0].split()[1]
        log(f"[{tag}] blocks={len(blocks)} verts={len(V)} faces={Nf} "
            f"adj_pairs={len(adj_pairs)} rss={int(rss)//1024}MB")

        mesh_o3 = o3d.t.geometry.TriangleMesh(
            o3d.core.Tensor(V.astype(np.float32)),
            o3d.core.Tensor(F.astype(np.uint32)))
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(mesh_o3)

        fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        fn_len = np.linalg.norm(fn, axis=1); fn_len[fn_len == 0] = 1e-12
        fn = fn / fn_len[:, None]
        fc = (V[F[:, 0]] + V[F[:, 1]] + V[F[:, 2]]) / 3.0

        # ---- 局部地面高度（C2 用）----
        if HEIGHT_CLASSES:
            gnd, ginfo = local_ground(fc, GROUND_CELL_M)
            ZREL = fc[:, 2] - gnd
            log(f"[{tag}] local ground: " + json.dumps(ginfo, ensure_ascii=False))
        else:
            gnd = None; ZREL = None; ginfo = None

        ncls = len(CLASSES)
        W = np.zeros((Nf, ncls + 1), np.float32)
        C = np.zeros((Nf, ncls + 1), np.uint16)
        Vcnt = np.zeros(Nf, np.uint16)

        frames = sorted(f for f in os.listdir(f"{SEG}/{tag}") if f.endswith(".npz"))
        entry_by_gi = {v["global_index"]: v for v in poses[tag]["frames"].values()}
        K = poses[tag]["K"]; wh_full = poses[tag]["wh"][0]
        Dcoef = poses[tag].get("D") or K[4:8]
        normal_rejected = Counter()
        hole_counts = Counter()
        hole_vox = {}
        hole_kept_counts = Counter()
        sparse_rows = []

        xmin, xmax = float(V[:, 0].min()), float(V[:, 0].max())
        ymin, ymax = float(V[:, 1].min()), float(V[:, 1].max())
        z_ground = float(np.percentile(V[:, 2], 1.0))
        log(f"[{tag}] bbox x[{xmin:.1f},{xmax:.1f}] y[{ymin:.1f},{ymax:.1f}] "
            f"z_ground={z_ground:.1f}")

        for k, fr in enumerate(frames):
            gi = int(fr.split("_")[1].split(".")[0])
            z = np.load(f"{SEG}/{tag}/{fr}")
            lm = z["label_map"]; cf = z["conf_map"]
            H, Wd = lm.shape
            scale = Wd / float(wh_full)
            entry = entry_by_gi.get(gi)
            if entry is None:
                log(f"[{tag}] {fr}: pose missing"); continue
            Rc = np.array(entry["R_wc"]); Cc = np.array(entry["C"])
            dirs = ray_dirs(K, Dcoef, Wd, H, scale)
            dirs = dirs @ Rc.T
            dirs = dirs / np.linalg.norm(dirs, axis=2)[:, :, None]
            dirs_flat = dirs.reshape(-1, 3)
            rays = o3d.core.Tensor(np.concatenate(
                [np.tile(Cc, (H * Wd, 1)), dirs_flat], axis=1).astype(np.float32))
            ans = scene.cast_rays(rays)
            t_hit = ans["t_hit"].numpy()
            prim = ans["primitive_ids"].numpy().astype(np.int64)
            pnorm = ans["primitive_normals"].numpy()
            hit = np.isfinite(t_hit)
            lab = lm.reshape(-1); conf = cf.reshape(-1).astype(np.float32)
            sel = hit & (lab > 0)
            fids = prim[sel]; d = t_hit[sel]; cs = conf[sel]
            cosv = np.abs(np.einsum("ij,ij->i", pnorm[sel], dirs_flat[sel]))
            wgt = cs * np.clip(cosv, 0, 1) / (1.0 + (d / D0) ** 2)
            pix = np.flatnonzero(sel)
            for L in np.unique(lab[sel]):
                mk = lab[sel] == L
                cls = CLASSES[int(L) - 1]
                f = fids[mk]; w = wgt[mk]
                ok = normal_ok(cls, fn[f, 2], ZREL[f] if ZREL is not None else None)
                if not ok.all():
                    normal_rejected[cls] += int((~ok).sum())
                if SPARSE_OUT:
                    # 拒绝票也要留档：按 face 聚合后写 sparse 记录
                    if (~ok).any():
                        sparse_rows.append(group_agg(
                            f[~ok], w[~ok], cs[mk][~ok], d[mk][~ok], cosv[mk][~ok],
                            pix[mk][~ok], Wd, gi, int(L), 1))
                f = f[ok]; w = w[ok]
                if len(f) == 0:
                    continue
                np.add.at(W[:, int(L)], f, w.astype(np.float32))
                uf = np.unique(f)
                C[uf, int(L)] += 1
                if SPARSE_OUT:
                    sparse_rows.append(group_agg(
                        fids[mk][ok], wgt[mk][ok], cs[mk][ok], d[mk][ok], cosv[mk][ok],
                        pix[mk][ok], Wd, gi, int(L), 0))
            if len(fids):
                Vcnt[np.unique(fids)] += 1

            # 破洞候选：只统计玻璃/水面未命中，并做内边界/朝天/多视角过滤
            hole_lab = {CID["water_pond"], CID["building_facade_glass"]}
            miss = (~hit) & (lab > 0) & np.isin(lab, list(hole_lab))
            if miss.any():
                midx = np.where(miss)[0]
                rd = dirs_flat[midx]
                up = rd[:, 2] >= -0.05
                t = np.full(len(midx), np.inf)
                t[~up] = (z_ground - Cc[2]) / rd[~up, 2]
                behind = (~up) & (t <= 0)
                p = np.zeros((len(midx), 3), np.float64)
                ok_t = (~up) & (~behind)
                p[ok_t] = Cc[None, :] + t[ok_t, None] * rd[ok_t]
                oob = np.zeros(len(midx), bool)
                oob[ok_t] = ~((p[ok_t, 0] >= xmin + HOLE_MARGIN) &
                              (p[ok_t, 0] <= xmax - HOLE_MARGIN) &
                              (p[ok_t, 1] >= ymin + HOLE_MARGIN) &
                              (p[ok_t, 1] <= ymax - HOLE_MARGIN))
                valid = ok_t & (~oob)
                for L in np.unique(lab[midx]):
                    m0 = lab[midx] == L
                    cls = CLASSES[int(L) - 1]
                    hole_counts[(cls, "candidate")] += int(m0.sum())
                    hole_counts[(cls, "upward")] += int((m0 & up).sum())
                    hole_counts[(cls, "behind")] += int((m0 & behind).sum())
                    hole_counts[(cls, "oob")] += int((m0 & oob).sum())
                    hole_counts[(cls, "valid")] += int((m0 & valid).sum())
                    vpos = np.where(m0 & valid)[0]
                    if len(vpos) == 0:
                        continue
                    step = max(1, len(vpos) // HOLE_MAX_PER_FRAME)
                    for j in vpos[::step]:
                        pp = p[j]; fi = int(midx[j])
                        vox = (int(round(pp[0] / HOLE_VOX)),
                               int(round(pp[1] / HOLE_VOX)),
                               int(round(pp[2] / HOLE_VOX)))
                        key = (cls, vox)
                        item = hole_vox.get(key)
                        if item is None:
                            item = {"frames": set(), "point": pp.tolist(),
                                    "class": cls, "ray_origin": Cc.tolist(),
                                    "ray_dir": dirs_flat[fi].tolist()}
                            hole_vox[key] = item
                        item["frames"].add(gi)
            if (k + 1) % 10 == 0:
                rss = [l for l in open("/proc/self/status") if l.startswith("VmRSS")][0].split()[1]
                log(f"[{tag}] {k+1}/{len(frames)} rss={int(rss)//1024}MB "
                    f"elapsed={round(time.time()-t0)}s holes={len(hole_vox)}")

        # ---- 汇总：argmax / 证据 ----
        lab_best = np.argmax(W, axis=1).astype(np.uint8)
        w_best = W[np.arange(Nf), lab_best].astype(np.float32)
        Wtmp = W.copy(); Wtmp[np.arange(Nf), lab_best] = -1
        w_2nd = Wtmp.max(axis=1).astype(np.float32)
        del Wtmp
        conf_out = (w_best / np.maximum(w_best + w_2nd, 1e-9)).astype(np.float32)
        class_cnt = C[np.arange(Nf), lab_best].astype(np.uint16)
        evi = np.zeros(Nf, np.uint8)
        observed = (Vcnt >= OBS_MIN_VIEWS) & (class_cnt >= OBS_MIN_CLASS_VIEWS) & (w_best > 0)
        inferred = (Vcnt >= 1) & (w_best > 0) & (~observed)
        evi[observed] = 1; evi[inferred] = 2

        demoted_class = np.zeros(Nf, np.uint8)
        demoted_counts = Counter()

        def demote(where):
            """把 where 内、小类且 class_view_count<阈值 的面设为 unknown(0)。"""
            if MIN_CLASS_FRAMES <= 0:
                return 0
            small_ids = np.array([CID[c] for c in MIN_CLASS_FRAMES_CLASSES if c in CID], np.uint8)
            cand = where & np.isin(lab_best, small_ids) & (class_cnt < MIN_CLASS_FRAMES)
            if not cand.any():
                return 0
            for cid in np.unique(lab_best[cand]):
                demoted_counts[CLASSES[int(cid) - 1]] += int((cand & (lab_best == cid)).sum())
            demoted_class[cand] = lab_best[cand]
            lab_best[cand] = 0
            evi[cand] = 0
            conf_out[cand] = 0.0
            class_cnt[cand] = 0
            return int(cand.sum())

        demoted_pre = 0
        if MIN_FRAMES_MODE in ("pre", "both"):
            demoted_pre = demote(np.ones(Nf, bool))
            log(f"[{tag}] min-class-frames pre: demoted={demoted_pre}")

        # ---- 保边平滑：面 ID 邻接，同步 evi/conf/smoothed ----
        smoothed = np.zeros(Nf, np.uint8)
        flips_per_round = []
        for rnd in range(SMOOTH_ROUNDS):
            if len(adj_pairs) == 0:
                flips_per_round.append(0); continue
            a, b = adj_pairs[:, 0], adj_pairs[:, 1]
            same = np.einsum("ij,ij->i", fn[a], fn[b]) > np.cos(np.radians(30))
            a, b = a[same], b[same]
            if len(a) == 0:
                flips_per_round.append(0); continue
            wa = w_best[a]; wb = w_best[b]
            weaker = np.where(wa < wb, a, b)
            stronger = np.where(wa < wb, b, a)
            flippable = ((lab_best[weaker] != lab_best[stronger]) &
                         (evi[weaker] != 1) & (evi[stronger] > 0) &
                         (lab_best[stronger] > 0))
            idx = weaker[flippable]
            src = stronger[flippable]
            if len(idx):
                lab_best[idx] = lab_best[src]
                evi[idx] = 2
                conf_out[idx] = conf_out[src] * 0.5
                smoothed[idx] = 1
                class_cnt[idx] = 0
            flips_per_round.append(int(len(idx)))
            log(f"[{tag}] smoothing round {rnd+1}: flips={len(idx)}")

        demoted_post = 0
        if MIN_FRAMES_MODE in ("post", "both"):
            demoted_post = demote(np.ones(Nf, bool))
            log(f"[{tag}] min-class-frames post: demoted={demoted_post}")

        assert int(((evi == 0) & (lab_best > 0)).sum()) == 0, "colored unknown found"

        # ---- 证据落盘 ----
        attr_path = f"{OUT}/{tag}_04_mesh_attributes.npz"
        payload = dict(
            label_id=lab_best.astype(np.uint8),
            confidence=conf_out.astype(np.float32),
            visible_view_count=Vcnt.astype(np.uint16),
            class_view_count=class_cnt.astype(np.uint16),
            evidence_type=evi.astype(np.uint8),
            smoothed=smoothed.astype(np.uint8),
            weight_best=w_best.astype(np.float32),
            classes=np.array(CLASSES),
            face_count=np.array([Nf], np.int64),
            face_order_sha1=np.array([hashlib.sha1(F.tobytes()).hexdigest()]),
        )
        if MIN_CLASS_FRAMES > 0:
            payload["demoted_class_id"] = demoted_class
        np.savez_compressed(attr_path, **payload)

        # ---- PLY ----
        palette = np.array([
            [0, 0, 0], [180, 180, 185], [120, 190, 235], [235, 180, 120],
            [110, 110, 115], [70, 70, 74], [200, 200, 205], [160, 150, 140],
            [60, 140, 60], [80, 170, 80], [110, 200, 110], [150, 130, 90],
            [130, 110, 80], [60, 110, 200], [220, 60, 60], [250, 210, 60],
            [240, 150, 40], [180, 120, 90], [140, 230, 140], [230, 120, 190],
            [120, 220, 220], [190, 190, 60]], np.uint8)
        pal = palette[:len(CLASSES) + 1]

        def write_ply(path, colors):
            nv, nf = len(V), len(F)
            with open(path, "wb") as f:
                f.write(b"ply\nformat binary_little_endian 1.0\n")
                f.write(f"element vertex {nv}\n".encode())
                f.write(b"property float x\nproperty float y\nproperty float z\n")
                f.write(f"element face {nf}\n".encode())
                f.write(b"property list uchar int vertex_indices\n")
                f.write(b"property uchar red\nproperty uchar green\nproperty uchar blue\n")
                f.write(b"end_header\n")
                f.write(V.astype(np.float32).tobytes())
                idx = F.astype("<i4")
                dt = np.dtype([("n", "u1"), ("v", "<i4", (3,)),
                               ("r", "u1"), ("g", "u1"), ("b", "u1")])
                data = np.empty(nf, dt)
                data["n"] = 3; data["v"] = idx
                data["r"] = colors[:, 0]; data["g"] = colors[:, 1]; data["b"] = colors[:, 2]
                f.write(data.tobytes())

        write_ply(f"{OUT}/{tag}_04_mesh_semantic.ply", pal[lab_best])
        col_evi = np.zeros((Nf, 3), np.uint8)
        col_evi[evi == 1] = (60, 180, 60)
        col_evi[evi == 2] = (240, 200, 60)
        col_evi[evi == 0] = (150, 150, 150)
        write_ply(f"{OUT}/{tag}_04_mesh_evidence.ply", col_evi)

        # ---- 统计 ----
        cnt_lab = Counter(CLASSES[i - 1] for i in lab_best[evi > 0])
        cnt_evi = Counter("observed" if v == 1 else ("inferred" if v == 2 else "unknown")
                          for v in evi)
        area = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]],
                                       V[F[:, 2]] - V[F[:, 0]]), axis=1) / 2
        area_lab = {}
        for i, c in enumerate(CLASSES):
            m = (lab_best == i + 1) & (evi > 0)
            area_lab[c] = round(float(area[m].sum()), 1)
        stats = {
            "region": tag, "faces": int(Nf), "blocks": blocks,
            "frames_used": len(frames),
            "adj_pairs": int(len(adj_pairs)),
            "smoothing_flips_per_round": flips_per_round,
            "smoothing_flips_total": int(sum(flips_per_round)),
            "normal_gate_rejected_votes": dict(normal_rejected),
            "label_face_counts": dict(cnt_lab),
            "label_face_area_m2": area_lab,
            "evidence_counts": dict(cnt_evi),
            "observed_ratio": round(float((evi == 1).mean()), 4),
            "inferred_ratio": round(float((evi == 2).mean()), 4),
            "unknown_ratio": round(float((evi == 0).mean()), 4),
            "attributes_file": os.path.basename(attr_path),
            "face_order_sha1": hashlib.sha1(F.tobytes()).hexdigest(),
            "hole_filter": {
                "margin_m": HOLE_MARGIN, "voxel_m": HOLE_VOX,
                "min_frames": HOLE_MIN_FRAMES,
                "raw_by_class_reason": {f"{k[0]}|{k[1]}": v for k, v in hole_counts.items()},
                "kept_voxels_by_class": dict(Counter(
                    item["class"] for item in hole_vox.values()
                    if len(item["frames"]) >= HOLE_MIN_FRAMES)),
            },
            "variant": {
                "gate_any_classes": sorted(ANY_CLASSES),
                "gate_height_classes": sorted(HEIGHT_CLASSES),
                "gate_height_min_m": HEIGHT_MIN_M if HEIGHT_CLASSES else None,
                "ground_local": (locals().get("ginfo") if HEIGHT_CLASSES else None),
                "smooth_rounds": SMOOTH_ROUNDS,
                "min_class_frames": MIN_CLASS_FRAMES,
                "min_class_frames_classes": sorted(MIN_CLASS_FRAMES_CLASSES),
                "min_frames_mode": MIN_FRAMES_MODE,
                "demoted_pre": demoted_pre,
                "demoted_post": demoted_post,
                "demoted_by_class": dict(demoted_counts),
            },
        }
        json.dump(stats, open(f"{OUT}/{tag}_04_stats.json", "w"),
                  ensure_ascii=False, indent=2)

        with open(f"{OUT}/{tag}_04_face_stats.csv", "w", newline="") as f:
            wcsv = csv.writer(f)
            wcsv.writerow(["class", "faces", "area_m2", "observed_faces",
                           "inferred_faces", "mean_conf", "mean_views"])
            for c in CLASSES:
                m = (lab_best == CID[c]) & (evi > 0)
                wcsv.writerow([c, int(m.sum()), round(float(area[m].sum()), 1),
                               int(((evi == 1) & (lab_best == CID[c])).sum()),
                               int(((evi == 2) & (lab_best == CID[c])).sum()),
                               round(float(conf_out[m].mean()) if m.any() else 0.0, 4),
                               round(float(Vcnt[m].mean()) if m.any() else 0.0, 2)])

        kept = []
        for (cls, vox), item in hole_vox.items():
            if len(item["frames"]) >= HOLE_MIN_FRAMES:
                kept.append({
                    "region": tag, "class": cls, "voxel": list(vox),
                    "ground_point": item["point"], "n_frames": len(item["frames"]),
                    "frames": sorted(item["frames"]),
                    "ray_origin": item["ray_origin"], "ray_dir": item["ray_dir"],
                })
                hole_kept_counts[cls] += 1
        kept.sort(key=lambda x: (x["class"], -x["n_frames"]))
        json.dump(kept, open(f"{OUT}/{tag}_03_hole_candidates.json", "w"),
                  ensure_ascii=False, indent=1)

        with open(f"{OUT}/{tag}_03_hole_breakdown.csv", "w", newline="") as f:
            wcsv = csv.writer(f)
            wcsv.writerow(["region", "class", "reason", "count"])
            for (cls, reason), cnt in sorted(hole_counts.items()):
                wcsv.writerow([tag, cls, reason, cnt])
            for cls, cnt in sorted(hole_kept_counts.items()):
                wcsv.writerow([tag, cls, "kept_voxels", cnt])

        # ---- sparse dump ----
        if SPARSE_OUT:
            os.makedirs(SPARSE_OUT, exist_ok=True)
            keys = ["frame_id", "face_id", "class_id", "n_px", "w_sum", "conf_mean",
                    "dist_mean", "cos_mean", "u0", "u1", "v0", "v1", "u_rep", "v_rep",
                    "gate_rejected"]
            out = {}
            for kk in keys:
                out[kk] = (np.concatenate([r[kk] for r in sparse_rows])
                           if sparse_rows else np.zeros(0))
            del sparse_rows
            # 按 (frame, face, class, gate) 排序，便于压缩与后续查询
            order = np.lexsort((out["gate_rejected"], out["class_id"],
                                out["face_id"], out["frame_id"]))
            for kk in keys:
                out[kk] = out[kk][order]
            del order
            np.savez_compressed(
                f"{SPARSE_OUT}/vote_sparse.npz",
                classes=np.array(CLASSES),
                vocab_sha256=np.array([hashlib.sha256(
                    open(f"{GATE}/gate2/01_scene_vocab.json", "rb").read()).hexdigest()]),
                mesh_sha256=np.array([hashlib.sha256(
                    open(f"{TERRA}/MINIA/MINIA.obj", "rb").read()).hexdigest()]),
                face_order_sha1=np.array([hashlib.sha1(F.tobytes()).hexdigest()]),
                **out,
            )
            log(f"[{tag}] sparse rows={len(out['face_id'])} "
                f"size={os.path.getsize(f'{SPARSE_OUT}/vote_sparse.npz')//1024//1024}MB")
    log(f"=== all done {round(time.time()-t_all,1)}s ===")


if __name__ == "__main__":
    main()
