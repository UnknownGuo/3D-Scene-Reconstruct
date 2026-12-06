#!/usr/bin/env python3
"""Gate3 Step3+4 — 全局最小深度 Z-Buffer（补丁1）+ 多视角加权投票 + 证据落盘（5090 twin）。

要点：
  - 两区各自一块 BVH：把该区(+缓冲)全部 Terra 块 OBJ 合入同一个 open3d RaycastingScene
    ——射线自然命中"全局最近面"，跨块穿墙投票天然被杜绝（补丁1 核心）；
  - 每帧：1024 半分辨率针孔射线 → 命中面 id/法线/深度 → 用该帧 label_map 给面投票
    权重 = conf · max(0,cosθ) / (1+(d/d0)^2)，d0=80m；
  - 水面/玻璃像素射线未命中 → 补丁1 破洞候选（03_hole_candidates.json）；
  - 证据四字段落盘：label/confidence/visible_view_count/evidence_type；
    保边平滑仅在法向夹角<30°的邻接面间进行；
  - 产出 04_mesh_semantic.ply / 04_mesh_evidence.ply（二进制 PLY，逐面 rgb）+ 统计 CSV/JSON。
位姿约定：+z_cam 前向（见 g3_step1）；poses_local.json 由 g3_export_poses.py 生成。
"""
import csv
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
import open3d as o3d
import trimesh

GATE = os.environ.get("GATE_DIR", "/mnt/d/guomingqi/3D-Scene-Construct")
TERRA = os.environ.get("TERRA_DIR", "/home/twin/terra_blocks")
OUT = os.environ.get("VOTE_OUT", "/home/twin/gate3_vote")
SEG = os.environ.get("SEG_OUT", "/home/twin/gate3_seg")
D0 = 80.0
RAY_W, RAY_H = 1024, 682  # 半分辨率射线网格(2048x1365 的一半，label_map 同尺寸)



def lean_obj(path):
    """numpy 瘦解析器：内存占用 ~文件尺寸的 2 倍（trimesh 5.2.2 解析器会膨胀 200+ 倍）。"""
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
    """边键排序法求邻接面对（仅共享整条边的面）。"""
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=0).astype(np.int64)
    e.sort(axis=1)
    key = e[:, 0] * (int(F.max()) + 1) + e[:, 1]
    order = np.argsort(key)
    key = key[order]; e = e[order]
    dup = np.where(np.diff(key) == 0)[0]
    return np.stack([e[dup, 0], e[dup + 1, 0]], axis=1).astype(np.int32)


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
            adj = face_adjacency_lean(Fb) + off_f
            adj_list.append(adj)
        off_v += len(Vb)
        off_f += len(Fb)
    V = np.vstack(V_list); del V_list
    F = np.vstack(F_list); del F_list
    adj_pairs = np.vstack(adj_list); del adj_list
    import gc; gc.collect()
    return blocks, V, F, adj_pairs.astype(np.int64)


def main():
    t_all = time.time()
    os.makedirs(f"{OUT}/logs", exist_ok=True)
    poses = json.load(open(f"{GATE}/gate3/poses_local.json"))
    vocab = json.load(open(f"{GATE}/gate2/01_scene_vocab.json"))
    CLASSES = [c["label"] for c in vocab["classes"]]
    CID = {c: i + 1 for i, c in enumerate(CLASSES)}
    logf = open(f"{OUT}/logs/vote_progress.log", "a")
    def rss_mb():
        with open("/proc/self/status") as f:
            for l in f:
                if l.startswith("VmRSS"):
                    return int(l.split()[1]) // 1024
        return -1

    def log(m):
        logf.write(m + "\n"); logf.flush()
        print(m, flush=True)
    log("=== vote started ===")
    for tag in ("A", "B"):
        t0 = time.time()
        blocks, V, F, adj_pairs = load_region(tag)
        Nf = len(F)
        import gc; gc.collect()
        with open("/proc/self/status") as f:
            rss = [l for l in f if l.startswith("VmRSS")][0].split()[1]
        log(f"[{tag}] blocks={len(blocks)} verts={len(V)} faces={Nf} rss={int(rss)//1024}MB")
        # BVH
        mesh_o3 = o3d.t.geometry.TriangleMesh(
            o3d.core.Tensor(V.astype(np.float32)),
            o3d.core.Tensor(F.astype(np.uint32)))
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(mesh_o3)
        # 面法线/质心
    
        fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        fn_len = np.linalg.norm(fn, axis=1); fn_len[fn_len == 0] = 1e-12
        fn = fn / fn_len[:, None]
        fc = (V[F[:, 0]] + V[F[:, 1]] + V[F[:, 2]]) / 3.0
        # 相邻面（保边平滑用，仅同块内）
        # 投票矩阵（float16 省内存）
        W = np.zeros((Nf, len(CLASSES) + 1), np.float16)
        frames = [f for f in os.listdir(f"{SEG}/{tag}") if f.endswith(".npz")]
        hole_cands = []
        D2TH = D0 * D0 * 4 * 4  # (2*d0)^2 之后权重忽略不计，不再累计视图
        view_frames = defaultdict(set)  # fid -> frame k(压缩为序号)
        fid_of = {}
        for k, fr in enumerate(sorted(frames)):
            gi = int(fr.split("_")[1].split(".")[0])
            z = np.load(f"{SEG}/{tag}/{fr}")
            lm = z["label_map"]; cf = z["conf_map"]
            H, Wd = lm.shape
            wh_full = poses[tag]["wh"][0]
            scale = Wd / wh_full
            fx, fy, cx, cy = [poses[tag]["K"][i] * scale for i in (0, 1, 2, 3)]
            fr_entry = poses[tag]["frames"].get(
                next((n for n in poses[tag]["frames"] if poses[tag]["frames"][n]["global_index"] == gi), None), None)
            if fr_entry is None:
                log(f"[{tag}] {fr}: pose missing"); continue
            Rc = np.array(fr_entry["R_wc"]); Cc = np.array(fr_entry["C"])
            us = np.arange(Wd); vs = np.arange(H)
            uu, vv = np.meshgrid(us, vs)
            dirs = np.stack([(uu + 0.5 - cx) / fx, (vv + 0.5 - cy) / fy,
                             np.ones_like(uu, np.float64)], axis=-1)
            dirs = (dirs @ Rc.T)  # 相机系→世界系（+z 前向约定，R_wc 的行即相机轴）
            dirs = dirs / np.linalg.norm(dirs, axis=2)[:, :, None]
            rays = o3d.core.Tensor(np.concatenate(
                [np.tile(Cc, (H * Wd, 1)), dirs.reshape(-1, 3)], axis=1).astype(np.float32))
            ans = scene.cast_rays(rays)
            t_hit = ans["t_hit"].numpy()
            prim = ans["primitive_ids"].numpy().astype(np.int64)
            pnorm = ans["primitive_normals"].numpy()
            hit = np.isfinite(t_hit)
            # 投票
            lab = lm.reshape(-1); conf = cf.reshape(-1).astype(np.float32)
            sel = hit & (lab > 0)
            fids = prim[sel]; d = t_hit[sel]; cs = conf[sel]
            cosv = np.abs(np.einsum("ij,ij->i", pnorm[sel], dirs.reshape(-1, 3)[sel]))
            wgt = cs * np.clip(cosv, 0, 1) / (1.0 + (d / D0) ** 2)
            for L in np.unique(lab[sel]):
                mk = lab[sel] == L
                np.add.at(W[:, L], fids[mk], wgt[mk].astype(np.float16))
            # 视图位图（近似：每面记录首次帧序号集合太大，用二值 OR 的位数组按字节）
            for f in np.unique(fids):
                view_frames.setdefault(int(f), set()).add(k)
            # 破洞候选：水面/玻璃类像素未命中
            hole_lab = {CID["water_pond"], CID["building_facade_glass"]}
            miss = (~hit) & (lab > 0) & np.isin(lab, list(hole_lab))
            if miss.any():
                flat = np.where(miss)[0]
                step = max(1, len(flat) // 200)
                for fi in flat[::step]:
                    L = CLASSES[int(lab[fi]) - 1]
                    rd = dirs.reshape(-1, 3)[fi]
                    hole_cands.append({"region": tag, "global_index": gi,
                                       "pixel": [int(fi % Wd), int(fi // Wd)],
                                       "class": L, "ray_origin": [float(v) for v in Cc],
                                       "ray_dir": [float(v) for v in rd]})
            if (k + 1) % 10 == 0:
                with open("/proc/self/status") as f:
                    rss = [l for l in f if l.startswith("VmRSS")][0].split()[1]
                log(f"[{tag}] {k+1}/{len(frames)} rss={int(rss)//1024}MB elapsed={round(time.time()-t0)}s holes={len(hole_cands)}")
        # 汇总
        Wf = W.astype(np.float32)
        lab_best = np.argmax(Wf, axis=1)
        w_best = Wf[np.arange(Nf), lab_best]
        Wtmp = Wf.copy(); Wtmp[np.arange(Nf), lab_best] = -1
        w_2nd = Wtmp.max(axis=1)
        conf_out = w_best / np.maximum(w_best + w_2nd, 1e-9)
        cnt = np.array([len(view_frames.get(i, ())) for i in range(Nf)])
        evi = np.zeros(Nf, np.uint8)  # 0 unknown 1 observed 2 inferred
        evi[(cnt >= 3) & (w_best > 0)] = 1
        evi[(cnt >= 1) & (cnt < 3) & (w_best > 0)] = 2
        # 保边平滑（两轮）：仅法向夹角<30° 的邻接间传播主标签
        for _ in range(2):
            a, b = adj_pairs[:, 0], adj_pairs[:, 1]
            same = (np.einsum("ij,ij->i", fn[a], fn[b]) > np.cos(np.radians(30)))
            a, b = a[same], b[same]
            wa = w_best[a]; wb = w_best[b]
            weaker = np.where(wa < wb, a, b); stronger = np.where(wa < wb, b, a)
            flippable = (lab_best[weaker] != lab_best[stronger]) & (evi[weaker] != 1)
            # 只把弱面翻成强面同标签（保守）
            lab_best[weaker[flippable]] = lab_best[stronger[flippable]]
        # PLY 落盘（二进制，逐面 rgb）
        palette = (np.array([
            [180,180,185],[120,190,235],[235,180,120],[110,110,115],
            [70,70,74],[200,200,205],[160,150,140],[60,140,60],
            [80,170,80],[110,200,110],[150,130,90],[130,110,80],
            [60,110,200],[220,60,60],[250,210,60],[240,150,40],
            [180,120,90],[140,230,140],[230,120,190],[120,220,220],[190,190,60]],
            np.float32) / 255.0 * 255).astype(np.uint8)
        pal = np.zeros((len(CLASSES) + 1, 3), np.uint8); pal[1:] = palette[:len(CLASSES)]
        def write_ply(path, colors):
            nv, nf = len(V), len(F)
            with open(path, "wb") as f:
                f.write(f"""ply\nformat binary_little_endian 1.0\n""".encode())
                f.write(f"element vertex {nv}\n".encode())
                f.write(b"property float x\nproperty float y\nproperty float z\n")
                f.write(f"element face {nf}\n".encode())
                f.write(b"property list uchar int vertex_indices\n")
                f.write(b"property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
                f.write(V.astype(np.float32).tobytes())
                idx = F.astype("<i4")
                rec = np.full((nf, 1), 3, np.uint8)
                dt = np.dtype([("n", "u1"), ("v", "<i4", (3,)),
                               ("r", "u1"), ("g", "u1"), ("b", "u1")])
                data = np.empty(nf, dt)
                data["n"] = 3; data["v"] = idx
                data["r"] = colors[:, 0]; data["g"] = colors[:, 1]; data["b"] = colors[:, 2]
                f.write(data.tobytes())
        col_sem = pal[lab_best]
        col_evi = np.zeros((Nf, 3), np.uint8)
        col_evi[evi == 1] = (60, 180, 60); col_evi[evi == 2] = (240, 200, 60); col_evi[evi == 0] = (150, 150, 150)
        write_ply(f"{OUT}/{tag}_04_mesh_semantic.ply", col_sem)
        write_ply(f"{OUT}/{tag}_04_mesh_evidence.ply", col_evi)
        # 统计
        from collections import Counter
        cnt_lab = Counter(CLASSES[i - 1] for i in lab_best[evi > 0])
        cnt_evi = Counter("observed" if v == 1 else ("inferred" if v == 2 else "unknown") for v in evi)
        area = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1) / 2
        area_lab = {}
        for i, c in enumerate(CLASSES):
            m = (lab_best == i + 1) & (evi > 0)
            area_lab[c] = round(float(area[m].sum()), 1)
        stats = {"region": tag, "faces": int(Nf), "blocks": blocks,
                 "frames_used": len(frames),
                 "label_face_counts": dict(cnt_lab), "label_face_area_m2": area_lab,
                 "evidence_counts": dict(cnt_evi),
                 "observed_ratio": round(float((evi == 1).mean()), 4),
                 "unknown_ratio": round(float((evi == 0).mean()), 4)}
        json.dump(stats, open(f"{OUT}/{tag}_04_stats.json", "w"), ensure_ascii=False, indent=2)
        with open(f"{OUT}/{tag}_04_face_stats.csv", "w", newline="") as f:
            wcsv = csv.writer(f); wcsv.writerow(["class", "faces", "area_m2"])
            for c in CLASSES:
                m = (lab_best == CID[c]) & (evi > 0)
                wcsv.writerow([c, int(m.sum()), round(float(area[m].sum()), 1)])
        json.dump(hole_cands, open(f"{OUT}/{tag}_03_hole_candidates.json", "w"), ensure_ascii=False, indent=1)
        log(f"[{tag}] done {round(time.time()-t0)}s stats={json.dumps(stats, ensure_ascii=False)[:400]}")
    log(f"=== all done {round(time.time()-t_all,1)}s ===")


if __name__ == "__main__":
    main()
