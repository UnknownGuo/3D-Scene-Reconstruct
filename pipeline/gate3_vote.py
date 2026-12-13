#!/usr/bin/env python3
"""Gate3 Step3+4 v2 — 全局 Z-Buffer + 多视角投票 + 逐面证据落盘（labwire 3060）。

相对 v1 的修复（对应 Gate0-3 复核报告 G3-3/G3-4/G3-5/G3-6）：
  1. 邻接表返回“面 ID”而不是“顶点 ID”；保边平滑不再空转，日志打印翻转数。
  2. W 改 float32；新增逐类帧计数 C（uint16），用于 class_view_count。
  3. 证据四字段落盘：04_mesh_attributes.npz（label_id/confidence/
     visible_view_count/evidence_type/class_view_count/smoothed/weight_best）。
  4. 射线用 cv2.undistortPoints 去除 K 中的 k1,k2,p1,p2 畸变。
  5. 投票加法向门控：屋顶/地面类只收水平面，立面/玻璃类只收垂直面。
  6. observed 要求“≥3 帧命中 + 获胜类≥2 帧”，单帧检出不升 observed。
  7. 破洞候选只保留“落在有效内边界 + 不朝天 + 同 0.5m 体素≥2 帧”；
     输出 kept/oob/upward/single_view 分解 CSV，透明剔除 70%+ 伪破洞。
  8. 平滑翻转同步 evi=2、confidence、smoothed，绝不制造“有色 unknown”。

产物：
  {tag}_03_hole_candidates.json / {tag}_03_hole_breakdown.csv
  {tag}_04_mesh_semantic.ply / {tag}_04_mesh_evidence.ply
  {tag}_04_mesh_attributes.npz
  {tag}_04_stats.json / {tag}_04_face_stats.csv / run_meta.json
位姿约定：+z_cam 前向（见 g3_step1）；poses_local.json 由 g3_export_poses.py 生成。
"""
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_config, memory_rss_mb, write_run_meta  # noqa: E402
import vote_ops  # noqa: E402

CFG = load_config()
PROJECT = CFG["project"]
PATHS = CFG["paths"]
VCFG = CFG["gate3"]["vote"]
GATE = os.environ.get("GATE_DIR", PROJECT["stage1_sem"])
TERRA = os.environ.get("TERRA_DIR", PROJECT["terra_dir"])
MESH_MANIFEST = os.environ.get("MESH_MANIFEST")
OUT = os.environ.get("VOTE_OUT", PATHS["pilot_vote"])
SEG = os.environ.get("SEG_OUT", PATHS["pilot_seg"])
D0 = float(VCFG["d0"])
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


def normal_ok(cls, nz):
    """nz 为面法线的 z 分量（绝对值使用）。返回布尔数组。"""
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
    tri = np.tile(np.arange(nf, dtype=np.int64), 3)  # edge-major: 3 edges per face in concatenation order  # 与 3N 条边一一对应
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
    if MESH_MANIFEST:
        import mesh_io
        manifest = json.load(open(MESH_MANIFEST, encoding="utf-8"))
        entry = manifest["meshes"][tag]
        mesh = mesh_io.load_mesh(entry["path"])
        digest = mesh_io.mesh_digest(mesh)
        if entry.get("digest") and digest != entry["digest"]:
            raise ValueError(f"mesh digest mismatch for {tag}: manifest={entry['digest']} actual={digest}")
        V = np.asarray(mesh["vertices"], np.float32)
        F = np.asarray(mesh["faces"], np.int32)
        adj = face_adjacency_lean(F).astype(np.int64)
        return [entry["path"]], V, F, adj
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


def camera_dirs_to_world(dirs, R_wc):
    """相机系方向 -> 世界系方向。

    R_wc 是 world->camera（x_cam = R_wc @ x_world，见 g3_export_poses.py）。
    dirs 是行向量形式 (..., 3)，所以 d_world = d_cam @ R_wc。
    """
    return dirs @ R_wc


def main():
    import open3d as o3d
    t_all = time.time()
    os.makedirs(f"{OUT}/logs", exist_ok=True)
    write_run_meta(OUT, CFG, "gate3_vote",
                   inputs={"gate": GATE, "seg": SEG, "terra": TERRA},
                   extra={"regions": os.environ.get("VOTE_REGIONS", "A,B").split(",")})
    poses = json.load(open(f"{GATE}/gate3/poses_local.json"))
    vocab = json.load(open(f"{GATE}/gate2/01_scene_vocab.json"))
    CLASSES = [c["label"] for c in vocab["classes"]]
    CID = {c: i + 1 for i, c in enumerate(CLASSES)}
    logf = open(f"{OUT}/logs/vote_progress.log", "a")

    def log(m):
        logf.write(m + "\n"); logf.flush()
        print(m, flush=True)

    log("=== vote v2 started ===")
    for tag in os.environ.get("VOTE_REGIONS", "A,B").split(","):
        t0 = time.time()
        blocks, V, F, adj_pairs = load_region(tag)
        Nf = len(F)
        import gc; gc.collect()
        log(f"[{tag}] blocks={len(blocks)} verts={len(V)} faces={Nf} "
            f"adj_pairs={len(adj_pairs)} rss={memory_rss_mb()}MB")

        mesh_o3 = o3d.t.geometry.TriangleMesh(
            o3d.core.Tensor(V.astype(np.float32)),
            o3d.core.Tensor(F.astype(np.uint32)))
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(mesh_o3)

        fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        fn_len = np.linalg.norm(fn, axis=1); fn_len[fn_len == 0] = 1e-12
        fn = fn / fn_len[:, None]

        ncls = len(CLASSES)
        W = np.zeros((Nf, ncls + 1), np.float32)
        C = np.zeros((Nf, ncls + 1), np.uint16)   # 逐类帧数
        Vcnt = np.zeros(Nf, np.uint16)            # 任意类命中帧数（legacy visible）
        VcntValid = np.zeros(Nf, np.uint16)       # 门控后有效帧数

        frames = sorted(f for f in os.listdir(f"{SEG}/{tag}") if f.endswith(".npz"))
        entry_by_gi = {v["global_index"]: v for v in poses[tag]["frames"].values()}
        K = poses[tag]["K"]; wh_full = poses[tag]["wh"][0]
        Dcoef = poses[tag].get("D") or K[4:8]
        normal_rejected = Counter()
        hole_counts = Counter()
        hole_vox = {}
        hole_kept_counts = Counter()

        # 有效内边界：去掉外圈 HOLE_MARGIN 米；地面高度用 1% 分位近似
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
            dirs = camera_dirs_to_world(dirs, Rc)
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
            # 逐类法向门控；先求整帧每面有效像素数，再做帧内归一。
            valid = np.zeros(len(fids), bool)
            for L in np.unique(lab[sel]):
                mk = lab[sel] == L
                cls = CLASSES[int(L) - 1]
                ok = normal_ok(cls, fn[fids[mk], 2])
                valid[mk] = ok
                if not ok.all():
                    normal_rejected[cls] += int((~ok).sum())
            if valid.any():
                add, _, _ = vote_ops.aggregate_frame(
                    fids[valid], lab[sel][valid], wgt[valid], Nf, ncls)
                W += add.astype(np.float32)
                for L in np.unique(lab[sel][valid]):
                    C[np.unique(fids[valid][lab[sel][valid] == L]), int(L)] += 1
                VcntValid[np.unique(fids[valid])] += 1
            if len(fids):
                Vcnt[np.unique(fids)] += 1

            # 破洞候选：只统计玻璃/水面未命中，并做内边界/朝天/多视角过滤
            hole_labels = [x for x in ("water", "water_pond", "building_facade_glass")
                           if x in CID]
            hole_lab = {CID[x] for x in hole_labels}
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
                cand = []
                for L in np.unique(lab[midx]):
                    m0 = lab[midx] == L
                    cls = CLASSES[int(L) - 1]
                    hole_counts[(cls, "candidate")] += int(m0.sum())
                    hole_counts[(cls, "upward")] += int((m0 & up).sum())
                    hole_counts[(cls, "behind")] += int((m0 & behind).sum())
                    hole_counts[(cls, "oob")] += int((m0 & oob).sum())
                    hole_counts[(cls, "valid")] += int((m0 & valid).sum())
                    vpos = np.where(m0 & valid)[0]
                    if len(vpos):
                        for j in vpos:
                            cand.append({"frame": gi, "pixel": int(midx[j]),
                                         "class": cls, "idx": int(j),
                                         "point": p[j]})
                selected = vote_ops.sample_hole_candidates(cand, HOLE_MAX_PER_FRAME)
                for c in selected:
                    pp = c["point"]; fi = c["idx"]; cls = c["class"]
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
                log(f"[{tag}] {k+1}/{len(frames)} rss={memory_rss_mb()}MB "
                    f"elapsed={round(time.time()-t0)}s holes={len(hole_vox)}")

        # ---- 汇总：argmax / 证据 ----
        lab_best = np.argmax(W, axis=1).astype(np.uint8)
        w_best = W[np.arange(Nf), lab_best].astype(np.float32)
        Wtmp = W.copy(); Wtmp[np.arange(Nf), lab_best] = -1
        w_2nd = Wtmp.max(axis=1).astype(np.float32)
        del Wtmp
        conf_out = (w_best / np.maximum(w_best + w_2nd, 1e-9)).astype(np.float32)
        class_cnt = C[np.arange(Nf), lab_best].astype(np.uint16)
        evi = vote_ops.classify_evidence(
            VcntValid, class_cnt, w_best,
            observed_min_views=OBS_MIN_VIEWS,
            observed_min_class_views=OBS_MIN_CLASS_VIEWS)

        # ---- 保边平滑：面 ID 邻接，同步 evi/conf/smoothed ----
        smoothed = np.zeros(Nf, np.uint8)
        flips_per_round = []
        for rnd in range(2):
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
        assert int(((evi == 0) & (lab_best > 0)).sum()) == 0, "colored unknown found"

        # ---- 证据落盘 ----
        attr_path = f"{OUT}/{tag}_04_mesh_attributes.npz"
        np.savez_compressed(
            attr_path,
            label_id=lab_best.astype(np.uint8),
            confidence=conf_out.astype(np.float32),
            visible_view_count=Vcnt.astype(np.uint16),
            valid_view_count=VcntValid.astype(np.uint16),
            class_view_count=class_cnt.astype(np.uint16),
            evidence_type=evi.astype(np.uint8),
            smoothed=smoothed.astype(np.uint8),
            weight_best=w_best.astype(np.float32),
            classes=np.array(CLASSES),
            face_count=np.array([Nf], np.int64),
            face_order_sha1=np.array([hashlib.sha1(F.tobytes()).hexdigest()]),
        )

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
        }
        json.dump(stats, open(f"{OUT}/{tag}_04_stats.json", "w"),
                  ensure_ascii=False, indent=2)

        with open(f"{OUT}/{tag}_gate_rejections.csv", "w", newline="") as f:
            wcsv = csv.writer(f)
            wcsv.writerow(["region", "gate", "class", "count"])
            for cls, cnt in sorted(normal_rejected.items()):
                wcsv.writerow([tag, "normal", cls, cnt])
            for (cls, reason), cnt in sorted(hole_counts.items()):
                wcsv.writerow([tag, "hole_" + reason, cls, cnt])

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

        # 破洞候选：只保留 ≥HOLE_MIN_FRAMES 帧的体素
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

        log(f"[{tag}] done {round(time.time()-t0)}s "
            f"observed={stats['observed_ratio']} unknown={stats['unknown_ratio']} "
            f"flips={stats['smoothing_flips_total']} kept_holes={len(kept)}")
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).decode().strip()
    except Exception:
        git_commit = "unknown"
    run_meta = {
        "gate": "Gate3 Step3+4 vote v2",
        "config_path": CFG["_config_path"],
        "config": CFG,
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git_commit": git_commit,
        "undistort": "cv2.undistortPoints(K, D=K[4:8])",
        "normal_gate": {"horizontal": sorted(HORIZ_CLASSES),
                        "vertical": sorted(VERT_CLASSES),
                        "horizontal_abs_nz_gt": HGT,
                        "vertical_abs_nz_lt": VLT},
        "evidence": {"observed_min_views": OBS_MIN_VIEWS,
                     "observed_min_class_views": OBS_MIN_CLASS_VIEWS,
                     "valid_view_count": "gate-passed frames; one per face/frame"},
        "hole_filter": {"margin_m": HOLE_MARGIN, "voxel_m": HOLE_VOX,
                        "min_frames": HOLE_MIN_FRAMES},
        "regions": os.environ.get("VOTE_REGIONS", "A,B").split(","),
        "mesh_manifest": MESH_MANIFEST,
    }
    json.dump(run_meta, open(f"{OUT}/run_meta.json", "w"), ensure_ascii=False, indent=2)
    log(f"=== all done {round(time.time()-t_all,1)}s ===")


if __name__ == "__main__":
    main()
