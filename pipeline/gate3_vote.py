#!/usr/bin/env python3
"""Gate3 Step3+4 v3 — 全局射线 + 多视角投票 + 逐面证据落盘。

本版相对 v2 的整改（任务书 R01–R13）：

R01  词表只有一份：投票与分割、导出、调色板共用 ``configs/scene_vocab_macro7.json``；
     每帧 NPZ 与每次投票都记录 vocab version + sha256；按 ID 查名称，不再按下标。
R02  网格清单必须声明坐标系/单位/上方向/变换并带摘要；读取后做相机-网格预检，
     控制点残差 P50/P90 落盘。
R03  只消费冻结选帧表（gate3.vote.frames_selected）里的 train 帧；缺位姿、多余 NPZ、
     跨 split、重复 global_index 均为错误；全部输出逐帧计数。
R04  计划/读取/匹配/投射/有效帧分开统计；空输入、全部未命中、全部拒绝、无正权票
     返回非零；observed 要求有效帧 >=3、赢家支持 >=2 且直接权重 >0。
R05  相机内参与畸变逐图读取（entry.K/D 可覆盖区域默认值），投影使用去畸变方向；
     未知模型在入口拒绝（见 colmap_io）。
R06  网格经 mesh_io 读取（面属性、截断、非有限值、摘要校验）。
R07  破洞候选全程使用原图像素索引 ``midx[j]`` 取方向，射线与地面点一致。
R08  局部地面高度来自正式入口的局部邻域估计；无可靠支持只记缺口诊断。
R09  平滑每轮用当前有效权重（直接或传播）比较；传播权重单独保存，observed 受保护。
R12  单一原子 run_meta；启动输入、路径、摘要、代码版本、导入模块、异常均写入。
R13  只对命中面做紧凑聚合，避免每帧分配全网格类别矩阵。

位姿约定：+z_cam 前向；``poses_local.json`` 的 ``R_wc`` 是 world->camera，
行向量方向 ``d_world = d_cam @ R_wc``（见 g3_export_poses.py / test_gate3_vote_rotation）。
"""
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from collections import Counter

import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (ClassTable, load_config, load_vocab, memory_rss_mb,  # noqa: E402
                    vocab_digest, write_run_meta)
import vote_ops  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = load_config()
PROJECT = CFG["project"]
PATHS = CFG["paths"]
VCFG = CFG["gate3"]["vote"]
GATE = os.environ.get("GATE_DIR", PROJECT["stage1_sem"])
TERRA = os.environ.get("TERRA_DIR", PROJECT["terra_dir"])
MESH_MANIFEST = os.environ.get("MESH_MANIFEST") or VCFG.get("mesh_manifest")
if MESH_MANIFEST and not os.path.isabs(MESH_MANIFEST):
    MESH_MANIFEST = os.path.join(REPO, MESH_MANIFEST)
OUT = os.environ.get("VOTE_OUT", PATHS["pilot_vote"])
SEG = os.environ.get("SEG_OUT", PATHS["pilot_seg"])
FRAMES_CSV = os.environ.get("FRAMES_CSV") or VCFG.get("frames_selected")
if FRAMES_CSV and not os.path.isabs(FRAMES_CSV):
    FRAMES_CSV = os.path.join(REPO, FRAMES_CSV)
VOCAB_PROFILE = os.environ.get("VOTE_VOCAB_PROFILE") or VCFG.get("vocab_profile", "macro7")
if VOCAB_PROFILE not in ("macro7", "legacy20"):
    raise ValueError("unknown vote vocabulary profile")
if VOCAB_PROFILE == "macro7":
    VOCAB_PATH = os.environ.get("VOTE_VOCAB") or VCFG.get("vocab") or os.path.join(
        REPO, "configs", "scene_vocab_macro7.json")
    if not os.path.isabs(VOCAB_PATH):
        VOCAB_PATH = os.path.join(REPO, VOCAB_PATH)
else:
    VOCAB_PATH = os.environ.get("VOTE_VOCAB") or PATHS["vocab"]
D0 = float(VCFG["d0"])
HOLE_MARGIN = float(os.environ.get("HOLE_MARGIN", VCFG["hole_margin"]))
HOLE_VOX = float(os.environ.get("HOLE_VOX", VCFG["hole_vox"]))
HOLE_MAX_PER_FRAME = int(os.environ.get("HOLE_MAX_PER_FRAME", VCFG["hole_max_per_frame"]))
HOLE_MIN_FRAMES = int(os.environ.get("HOLE_MIN_FRAMES", VCFG["hole_min_frames"]))
OBS_MIN_VIEWS = int(VCFG["observed_min_views"])
OBS_MIN_CLASS_VIEWS = int(VCFG["observed_min_class_views"])
LOCAL_GROUND_RADIUS = float(VCFG.get("local_ground_radius", 15.0))
LOCAL_GROUND_PCT = float(VCFG.get("local_ground_percentile", 5.0))
SMOOTH_MIN_ANGLE = float(VCFG.get("smoothing_min_angle_deg", 30.0))
REQUIRE_MESH_FRAME = bool(VCFG.get("require_mesh_frame", True)) and \
    os.environ.get("ALLOW_LEGACY_MESH") != "1"

HORIZ_CLASSES = set(VCFG["horizontal_classes"] if VOCAB_PROFILE == "macro7"
                    else VCFG.get("legacy_horizontal_classes", []))
VERT_CLASSES = set(VCFG["vertical_classes"] if VOCAB_PROFILE == "macro7"
                   else VCFG.get("legacy_vertical_classes", []))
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


face_adjacency_lean = vote_ops.face_adjacency_lean


def _apply_transform(V, spec):
    """Apply an explicit mesh->model transform; identity must be stated, not assumed."""
    if not spec:
        return V, None
    kind = spec.get("type")
    if kind == "identity":
        return V, np.eye(4)
    if kind == "matrix4":
        M = np.asarray(spec["matrix"], np.float64).reshape(4, 4)
        R = M[:3, :3]
        if (not np.isfinite(M).all() or not np.allclose(M[3], [0, 0, 0, 1])
                or not np.allclose(R.T @ R, np.eye(3)) or np.linalg.det(R) <= 0):
            raise ValueError("expected a finite rigid mesh transform")
        Vh = np.concatenate([V.astype(np.float64), np.ones((len(V), 1))], axis=1)
        out = (Vh @ M.T)[:, :3]
        return out.astype(np.float32), M
    raise ValueError(f"unsupported mesh transform type: {kind}")


def load_region(tag):
    if MESH_MANIFEST:
        import mesh_io
        manifest = json.load(open(MESH_MANIFEST, encoding="utf-8"))
        entry = manifest["meshes"][tag]
        for key in ("path", "digest"):
            if not entry.get(key):
                raise ValueError(f"mesh manifest {tag}: missing {key}")
        if REQUIRE_MESH_FRAME:
            for key in ("coordinate_frame", "units", "up_axis", "transform"):
                if key not in entry:
                    raise ValueError(f"mesh manifest {tag}: missing {key} "
                                     f"(strict frame binding; set ALLOW_LEGACY_MESH=1 for legacy)")
            if entry["units"] != "m" or entry["up_axis"] != "z":
                raise ValueError("mesh units and up_axis must be m and z")
            if not entry["coordinate_frame"] or not entry["transform"]:
                raise ValueError("empty coordinate_frame or transform")
        mesh = mesh_io.load_mesh(entry["path"])
        digest = mesh_io.mesh_digest(mesh)
        if digest != entry["digest"]:
            raise ValueError(f"mesh digest mismatch for {tag}: manifest={entry['digest']} actual={digest}")
        V = np.asarray(mesh["vertices"], np.float64)
        F = np.asarray(mesh["faces"], np.int32)
        M = None
        if entry.get("transform"):
            V, M = _apply_transform(V, entry["transform"])
        adj = face_adjacency_lean(F).astype(np.int64)
        info = {"entry": entry, "transform": M, "digest": digest}
        return [entry["path"]], V.astype(np.float32), F, adj, info
    if VOCAB_PROFILE == "macro7":
        raise ValueError("macro7 requires a COLMAP mesh manifest")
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
    return blocks, V, F, adj_pairs.astype(np.int64), {"entry": None, "transform": None}


def camera_of(entry, poses_region):
    """Per-image camera first, region default second (R05)."""
    K = entry.get("K") or poses_region["K"]
    D = entry.get("D")
    if D is None:
        D = poses_region.get("D")
    if D is None:
        D = K[4:8]
    model = entry.get("camera_model", poses_region.get("camera_model", "OPENCV"))
    if model not in ("OPENCV", "FULL_OPENCV", "PINHOLE", "SIMPLE_PINHOLE"):
        raise ValueError(f"unsupported vote camera model: {model}")
    if model.endswith("PINHOLE") and np.any(D):
        raise ValueError("pinhole camera with distortion")
    wh = entry.get("wh") or poses_region["wh"]
    if np.isscalar(wh):
        wh = [wh, poses_region["wh"][1]]
    if len(wh) != 2 or min(wh) <= 0:
        raise ValueError("invalid camera dimensions")
    return np.asarray(K, np.float64), np.asarray(D, np.float64), wh


def ray_dirs(K, D, Wd, H, scale):
    """用 cv2.undistortPoints 生成去畸变的相机系方向（+z 前向）。"""
    sx, sy = (scale, scale) if np.isscalar(scale) else scale
    fx, fy, cx, cy = np.asarray(K[:4]) * [sx, sy, sx, sy]
    Kmat = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], np.float64)
    Darr = np.asarray(D, np.float64) if D is not None and len(D) > 0 else np.zeros(4, np.float64)
    us = np.arange(Wd, dtype=np.float64); vs = np.arange(H, dtype=np.float64)
    uu, vv = np.meshgrid(us, vs)
    pts = np.stack([uu + 0.5, vv + 0.5], axis=-1).reshape(-1, 1, 2)
    und = cv2.undistortPoints(pts, Kmat, Darr).reshape(H, Wd, 2)
    dirs = np.stack([und[..., 0], und[..., 1], np.ones_like(und[..., 0])], axis=-1)
    return dirs


def camera_dirs_to_world(dirs, R_wc):
    """R_wc 是 world->camera；行向量方向 d_world = d_cam @ R_wc。"""
    return dirs @ R_wc


def read_frame_table(path):
    """Frozen selection: unique global_index, train-only consumption, known fields."""
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"frozen frame table missing: {path}")
    rows = [dict(r) for r in csv.DictReader(open(path, encoding="utf-8", newline=""))]
    if not rows:
        raise ValueError(f"frozen frame table is empty: {path}")
    need = ("global_index", "split")
    miss = [k for k in need if k not in rows[0]]
    if miss:
        raise ValueError(f"frozen frame table missing columns: {miss}")
    seen = {}
    for r in rows:
        gi = int(r["global_index"])
        if gi in seen:
            raise ValueError(f"duplicate global_index in frame table: {gi}")
        if r["split"] not in ("train", "val", "test"):
            raise ValueError(f"invalid split {r['split']!r} for gi={gi}")
        seen[gi] = r
    return rows


def preflight_frames(rows, poses, tag):
    """Plan = frozen train frames for this region.  No silent skipping."""
    planned = [r for r in rows if r["split"] == "train" and r.get("region", tag) == tag]
    if not planned:
        raise ValueError(f"no train frames for region {tag} in frozen table")
    pose_frames = poses[tag]["frames"]
    by_gi = {int(v["global_index"]): (name, v) for name, v in pose_frames.items()}
    if len(by_gi) != len(pose_frames):
        raise ValueError("duplicate global_index in poses")
    problems = []
    matched = []
    for r in planned:
        gi = int(r["global_index"])
        item = by_gi.get(gi)
        if item is None:
            problems.append(f"missing pose for gi={gi} ({r.get('filename', '')})")
            continue
        name, entry = item
        if "filename" in r and r["filename"] and os.path.basename(name) != r["filename"]:
            problems.append(f"frame identity mismatch gi={gi}: pose={name} table={r['filename']}")
            continue
        if "split" in entry and entry["split"] != "train":
            problems.append(f"split mismatch gi={gi}: pose={entry['split']} table={r['split']}")
            continue
        matched.append((r, name, entry))
    if problems:
        raise ValueError("frame preflight failed:\n  " + "\n  ".join(problems[:20]))
    return planned, matched


def check_seg_dir(seg_dir, planned, tag):
    """Every NPZ must be one planned train frame; no extras, no cross-split."""
    if not os.path.isdir(seg_dir):
        raise FileNotFoundError(f"segmentation dir missing: {seg_dir}")
    files = sorted(f for f in os.listdir(seg_dir) if f.endswith(".npz"))
    if not files:
        raise FileNotFoundError(f"no segmentation NPZ in {seg_dir}")
    by_gi = {}
    for f in files:
        try:
            gi = int(f.split("_")[1].split(".")[0])
        except (IndexError, ValueError) as e:
            raise ValueError(f"bad segmentation filename: {f}") from e
        if gi in by_gi:
            raise ValueError(f"duplicate segmentation for gi={gi}: {by_gi[gi]} and {f}")
        by_gi[gi] = f
    planned_gi = {int(r["global_index"]) for r in planned}
    extra = sorted(set(by_gi) - planned_gi)
    if extra:
        raise ValueError(f"segmentation contains frames outside the frozen train selection: {extra[:10]}")
    missing = sorted(planned_gi - set(by_gi))
    if missing:
        raise ValueError(f"segmentation missing planned train frames: {missing[:10]}")
    return by_gi


def check_npz_vocab(z, table, path, profile):
    """Refuse a cache written with another vocabulary (R01/R10)."""
    if "classes" in z.files:
        saved = [str(x) for x in z["classes"].tolist()]
        if saved != table.classes:
            raise ValueError(f"{os.path.basename(path)}: classes {saved} != current {table.classes}")
    elif profile == "macro7":
        raise ValueError(f"{os.path.basename(path)}: missing classes digest; "
                         f"refusing an unverifiable segmentation cache")
    if profile == "macro7" and "vocab_sha256" not in z.files:
        raise ValueError(f"{path}: missing vocab_sha256")
    if "vocab_sha256" in z.files:
        saved = str(z["vocab_sha256"].tolist()[0])
        if saved != table.digest:
            raise ValueError(f"{os.path.basename(path)}: vocab sha mismatch "
                             f"{saved[:12]} != {table.digest[:12]}")


def check_frame_artifacts(path, z, row, table, expected_config):
    """Bind a prediction to the actual source, selection and completed inference."""
    from common import _sha256_file
    gi = int(row["global_index"])
    rel = os.path.join(row["flight"], row["filename"])
    if row.get("relative_path", rel) != rel:
        raise ValueError(f"source path mismatch for {gi}")
    src = os.path.join(os.environ.get("PHOTO_ROOT") or PROJECT["photo_root"], rel)
    keys = {"global_index": gi, "image": rel, "source_sha256": _sha256_file(src)}
    meta_path = path[:-4] + ".json"
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    with open(path[:-4] + ".done.json", encoding="utf-8") as f:
        done = json.load(f)
    config = meta.get("config_sha256")
    if not config or (expected_config and config != expected_config):
        raise ValueError(f"inconsistent inference config for {gi}")
    keys.update(config_sha256=config, vocab_sha256=table.digest)
    for k, value in keys.items():
        if (k not in z.files or z[k].item() != value or meta.get(k) != value
                or done.get(k) != value):
            raise ValueError(f"segmentation identity mismatch for {gi}: {k}")
    if (done.get("status") != "complete" or done.get("npz_sha256") != _sha256_file(path)
            or done.get("json_sha256") != _sha256_file(meta_path)):
        raise ValueError(f"incomplete or modified prediction for {gi}")
    if list(z["label_map"].shape[::-1]) != meta["label_wh"]:
        raise ValueError(f"label shape mismatch for {gi}")
    return config


def run():
    import open3d as o3d
    t_all = time.time()
    os.makedirs(f"{OUT}/logs", exist_ok=True)
    vocab = load_vocab(VOCAB_PATH)
    table = ClassTable(vocab)
    problems = table.validate(require_contiguous=(VOCAB_PROFILE == "macro7"),
                              require_rgb=(VOCAB_PROFILE == "macro7"))
    if VOCAB_PROFILE == "macro7":
        cfg_labels = list(CFG["gate2"]["macro7"]["expected_classes"])
        cfg_ids = [int(v) for v in CFG["gate2"]["macro7"]["class_ids"]]
        if table.classes != cfg_labels or table.ids != cfg_ids:
            problems.append(f"vocab != configs/default.yaml macro7: {table.classes}/{table.ids}")
    if problems:
        raise ValueError("vocabulary preflight failed: " + "; ".join(problems))
    CLASSES, CID, ID2LABEL = table.classes, table.cid, table.id2label
    NCLS = table.n_slots - 1
    PAL = table.palette()

    if not FRAMES_CSV:
        raise ValueError("gate3.vote.frames_selected is not configured")
    rows = read_frame_table(FRAMES_CSV)
    logf = open(f"{OUT}/logs/vote_progress.log", "a")

    def log(m):
        logf.write(m + "\n"); logf.flush()
        print(m, flush=True)

    log(f"=== vote v3 started vocab={table.version} sha={table.digest[:12]} ===")
    regions = os.environ.get("VOTE_REGIONS", "A,B").split(",")
    summary = {"vocab": {"profile": VOCAB_PROFILE, "path": VOCAB_PATH,
                         "version": table.version, "sha256": table.digest,
                         "classes": CLASSES, "ids": table.ids},
               "frames_csv": FRAMES_CSV, "regions": {}}
    for tag in regions:
        t0 = time.time()
        poses = json.load(open(f"{GATE}/gate3/poses_local.json"))
        if tag not in poses:
            raise ValueError(f"poses_local.json has no region {tag}")
        blocks, V, F, adj_pairs, mesh_info = load_region(tag)
        Nf = len(F)
        import gc; gc.collect()
        log(f"[{tag}] blocks={len(blocks)} verts={len(V)} faces={Nf} "
            f"adj_pairs={len(adj_pairs)} rss={memory_rss_mb()}MB")

        planned, matched = preflight_frames(rows, poses, tag)
        seg_by_gi = check_seg_dir(f"{SEG}/{tag}", planned, tag)
        log(f"[{tag}] planned={len(planned)} matched_pose={len(matched)} npz={len(seg_by_gi)}")

        # Camera-mesh frame preflight (R02): camera centres must surround this mesh.
        centers = np.asarray([np.asarray(e["C"], float) for _, _, e in matched])
        lo, hi = V.min(0), V.max(0)
        margin = 100.0
        inside = np.all((centers >= lo - margin) & (centers <= hi + margin), axis=1)
        frac_inside = float(inside.mean())
        log(f"[{tag}] frame preflight: centres within bbox+{margin:.0f}m = {frac_inside:.3f}")
        if frac_inside < 0.5:
            raise ValueError(f"[{tag}] pose-mesh frame mismatch: only {frac_inside:.1%} of "
                             f"camera centres near the mesh bbox")
        # Scope check: if the mesh does not project into the registered frames,
        # the pose and mesh are different frames.  A transpose is logged for
        # diagnosis only; it is never accepted as a fix.
        vv = V[::max(1, len(V) // 4000)]
        fr_new, fr_old = [], []
        for _, _, entry in matched:
            Kc, Dc, whc = camera_of(entry, poses[tag])
            Rc = np.asarray(entry["R_wc"], float)
            Cc = np.asarray(entry["C"], float)
            for Ruse, bucket in ((Rc, fr_new), (Rc.T, fr_old)):
                xc = (Ruse @ (vv - Cc).T).T
                z = xc[:, 2]
                ok = z > 0.1
                mat = np.array([[Kc[0], 0, Kc[2]], [0, Kc[1], Kc[3]], [0, 0, 1]])
                uv = cv2.projectPoints(xc, np.zeros(3), np.zeros(3), mat, Dc)[0][:, 0]
                inb = ok & ((uv >= 0) & (uv < whc)).all(axis=1)
                bucket.append(float(inb.mean()))
        med_new = float(np.median(fr_new))
        min_new = float(np.min(fr_new))
        med_old = float(np.median(fr_old))
        log(f"[{tag}] mesh-in-frame fraction: R_wc median={med_new:.3f} min={min_new:.3f}; "
            f"R_wc.T median={med_old:.3f} (diagnostic only)")
        min_inframe = float(VCFG.get("min_mesh_inframe_fraction", 0.01))
        if med_new < min_inframe:
            raise ValueError(
                f"[{tag}] pose-mesh registration mismatch: only {med_new:.2%} of mesh "
                f"vertices project into the median registered frame (need >= {min_inframe:.1%}). "
                f"R_wc.T would give {med_old:.2%}; a transpose is not accepted as a fix "
                f"without an independent control point check.")
        residuals = None
        if mesh_info["entry"] and mesh_info["entry"].get("checkpoints"):
            residuals = []
            for cp in mesh_info["entry"]["checkpoints"]:
                p = np.asarray(cp["mesh"], float).reshape(1, 3)
                if mesh_info["transform"] is not None:
                    p, _ = _apply_transform(p, mesh_info["entry"]["transform"])
                q = np.asarray(cp["model"], float)
                residuals.append(float(np.linalg.norm(p[0] - q)))
            log(f"[{tag}] checkpoint residuals P50/P90/max = "
                f"{np.percentile(residuals, 50):.3f}/{np.percentile(residuals, 90):.3f}/{max(residuals):.3f} m")

            tolerance = float(VCFG.get("checkpoint_tolerance_m", 0.001))
            if not np.isfinite(residuals).all() or max(residuals) > tolerance:
                raise ValueError("checkpoint residual exceeds configured tolerance")

        # Optional spatial tiling keeps one global ray-depth competition.
        from vote_blocks import BlockScene, Checkpoint, identity
        tile = os.environ.get("VOTE_TILE_M", VCFG.get("tile_m"))
        every = int(os.environ.get("VOTE_CHECKPOINT_EVERY", VCFG.get("checkpoint_every", 0)))
        if every < 0 or (every and (VOCAB_PROFILE != "macro7" or not MESH_MANIFEST)):
            raise ValueError("checkpointing requires a macro7 mesh manifest and positive interval")
        if tile is not None:
            scene = BlockScene(V, F, float(tile))
            log(f"[{tag}] spatial tiles={len(scene.entries)} width={tile}m")
        else:
            mesh_o3 = o3d.t.geometry.TriangleMesh(
                o3d.core.Tensor(V.astype(np.float32)),
                o3d.core.Tensor(F.astype(np.uint32)))
            scene = o3d.t.geometry.RaycastingScene()
            scene.add_triangles(mesh_o3)

        fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        fn_len = np.linalg.norm(fn, axis=1); fn_len[fn_len == 0] = 1e-12
        fn = fn / fn_len[:, None]

        W = np.zeros((Nf, NCLS + 1), np.float32)
        C = np.zeros((Nf, NCLS + 1), np.uint16)
        if len(matched) > np.iinfo(np.uint16).max:
            raise ValueError("too many matched frames for uint16 per-face counters")
        # Historical visible_view_count counts labelled hits. Preserve that
        # contract. Geometry counts first hits, including unlabelled pixels.
        Gcnt = np.zeros(Nf, np.uint16)
        Vcnt = np.zeros(Nf, np.uint16)
        VcntValid = np.zeros(Nf, np.uint16)
        counters = Counter()
        normal_rejected = Counter()
        hole_counts = Counter()
        hole_vox = {}
        hole_kept_counts = Counter()

        xmin, xmax = float(V[:, 0].min()), float(V[:, 0].max())
        ymin, ymax = float(V[:, 1].min()), float(V[:, 1].max())
        ground_grid = vote_ops.GroundGrid(
            V, cell=float(VCFG.get("ground_grid_cell", 2.0)),
            radius=LOCAL_GROUND_RADIUS, percentile=LOCAL_GROUND_PCT)
        log(f"[{tag}] ground grid cells={ground_grid.nx}x{ground_grid.ny} "
            f"cell={ground_grid.cell}m radius={LOCAL_GROUND_RADIUS}m")
        hole_labels = [x for x in ("water", "water_pond", "building_facade_glass")
                       if x in CID]
        hole_label_ids = {CID[x] for x in hole_labels}

        checkpoint = None
        state = dict(weights=W, votes=C, visible=Vcnt, valid=VcntValid, geometry=Gcnt)
        if tile is not None:
            state["tile_hits"] = scene.hits
        if every:
            import vote_blocks
            binding = identity(
                [__file__, vote_blocks.__file__, vote_ops.__file__,
                 os.path.join(REPO, "pipeline", "common.py"),
                 os.path.join(REPO, "pipeline", "mesh_io.py"),
                 FRAMES_CSV, VOCAB_PATH, MESH_MANIFEST, f"{GATE}/gate3/poses_local.json"],
                [CFG["_config_sha256"], tag, mesh_info["digest"], tile,
                 HOLE_MARGIN, HOLE_VOX, HOLE_MAX_PER_FRAME, HOLE_MIN_FRAMES,
                 np.__version__, cv2.__version__, o3d.__version__])
            checkpoint = Checkpoint(os.path.join(OUT, "checkpoints", tag), binding, len(matched))
            state_args = (state, counters, normal_rejected, hole_counts, hole_vox)
        inference_config = None
        for k, (row, name, entry) in enumerate(matched):
            gi = int(row["global_index"])
            fr = seg_by_gi[gi]
            z = np.load(f"{SEG}/{tag}/{fr}")
            check_npz_vocab(z, table, fr, VOCAB_PROFILE)
            lm = z["label_map"]; cf = z["conf_map"]
            if lm.dtype.kind not in "iu":
                raise ValueError(f"{fr}: label_map dtype {lm.dtype}")
            if float(np.asarray(cf).max(initial=0)) > 1.0 or float(np.asarray(cf).min(initial=1)) < 0.0:
                raise ValueError(f"{fr}: confidence outside [0,1]")
            if not np.isfinite(np.asarray(cf, np.float32)).all():
                raise ValueError(f"{fr}: non-finite confidence")
            if lm.ndim != 2 or cf.shape != lm.shape or not lm.size:
                raise ValueError(f"{fr}: invalid label/confidence shape")
            if lm.min() < 0 or lm.max() > NCLS:
                bad_id = int(lm.min() if lm.min() < 0 else lm.max())
                raise ValueError(f"{fr}: label id {bad_id} not in vocabulary")
            if VOCAB_PROFILE == "macro7":
                inference_config = check_frame_artifacts(
                    f"{SEG}/{tag}/{fr}", z, row, table, inference_config)
            if checkpoint:
                checkpoint.note(f"{SEG}/{tag}/{fr[:-4]}.done.json")
                if k < checkpoint.start:
                    if k + 1 == checkpoint.start:
                        checkpoint.restore(*state_args)
                        log(f"[{tag}] restored {k+1} verified frames")
                    continue
            H, Wd = lm.shape
            K, D, wh_full = camera_of(entry, poses[tag])
            scale = (Wd / wh_full[0], H / wh_full[1])
            Rc = np.array(entry["R_wc"]); Cc = np.array(entry["C"])
            dirs = ray_dirs(K, D, Wd, H, scale)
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
            lab = lm.reshape(-1).astype(np.int64); conf = cf.reshape(-1).astype(np.float32)
            Gcnt[np.unique(prim[hit])] += 1
            sel = hit & (lab > 0)
            counters["read_frames"] += 1
            counters["projected_frames"] += 1
            counters["pixel_hits"] += int(hit.sum())
            counters["pixel_labelled_hits"] += int(sel.sum())
            fids = prim[sel]; d = t_hit[sel]; cs = conf[sel]
            cosv = np.abs(np.einsum("ij,ij->i", pnorm[sel], dirs_flat[sel]))
            wgt = cs * np.clip(cosv, 0, 1) / (1.0 + (d / D0) ** 2)
            valid = np.zeros(len(fids), bool)
            for L in np.unique(lab[sel]):
                mk = lab[sel] == L
                cls = ID2LABEL.get(int(L))
                if cls is None:
                    raise ValueError(f"{fr}: label id {L} not in vocabulary")
                if not table.enabled.get(cls, True):
                    continue
                ok = normal_ok(cls, fn[fids[mk], 2])
                valid[mk] = ok
                if not ok.all():
                    normal_rejected[cls] += int((~ok).sum())
            valid &= np.isfinite(wgt) & (wgt > 0)
            if valid.any():
                vf = fids[valid]; vl = lab[sel][valid]; vw = wgt[valid]
                uniq, add, _ = vote_ops.aggregate_frame_compact(vf, vl, vw, Nf, NCLS)
                W[uniq] += add.astype(np.float32)
                for L in np.unique(vl):
                    C[np.unique(vf[vl == L]), int(L)] += 1
                VcntValid[np.unique(vf)] += 1
                counters["valid_frames"] += 1
                counters["valid_pixels"] += int(valid.sum())
            if len(fids):
                Vcnt[np.unique(fids)] += 1

            # 破洞候选（R07/R08）：原像素索引 -> 原方向；局部地面，非全局分位。
            miss = (~hit) & (lab > 0) & np.isin(lab, list(hole_label_ids))
            if miss.any():
                midx = np.where(miss)[0]
                rd = dirs_flat[midx]
                up = rd[:, 2] >= -0.05
                t = np.full(len(midx), np.inf)
                behind = np.zeros(len(midx), bool)
                ground_ok = np.zeros(len(midx), bool)
                for jj in range(len(midx)):
                    if up[jj]:
                        continue
                    zg, kind = ground_grid.query(Cc[:2])
                    if zg is None:
                        # Camera outside the raster: start from the lowest
                        # supported ground and let the two-step find the cell.
                        zg = ground_grid.global_z
                        if not np.isfinite(zg):
                            continue
                    tt = None
                    for _ in range(3):
                        if abs(rd[jj, 2]) < 1e-9:
                            break
                        tt = (zg - Cc[2]) / rd[jj, 2]
                        if tt <= 0:
                            behind[jj] = True
                            break
                        pxy = Cc[:2] + tt * rd[jj, :2]
                        zg2, kind = ground_grid.query(pxy)
                        if zg2 is None:
                            tt = None
                            break
                        if abs(zg2 - zg) < 0.05:
                            zg = zg2
                            ground_ok[jj] = True
                            break
                        zg = zg2
                        tt = None
                    if ground_ok[jj]:
                        t[jj] = tt
                ok_t = ground_ok & (~behind)
                p = np.zeros((len(midx), 3), np.float64)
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
                    cls = ID2LABEL[int(L)]
                    hole_counts[(cls, "candidate")] += int(m0.sum())
                    hole_counts[(cls, "upward")] += int((m0 & up).sum())
                    hole_counts[(cls, "no_local_ground")] += int((m0 & ~(ground_ok | up | behind)).sum())
                    hole_counts[(cls, "behind")] += int((m0 & behind).sum())
                    hole_counts[(cls, "oob")] += int((m0 & oob).sum())
                    hole_counts[(cls, "valid")] += int((m0 & valid).sum())
                    vpos = np.where(m0 & valid)[0]
                    for j in vpos:
                        cand.append({"frame": gi, "pixel": int(midx[j]),
                                     "class": cls, "idx": int(j),
                                     "point": p[j]})
                hole_counts[("<all>", "sampled")] += len(
                    vote_ops.sample_hole_candidates(cand, HOLE_MAX_PER_FRAME))
                selected = vote_ops.sample_hole_candidates(cand, HOLE_MAX_PER_FRAME)
                for c in selected:
                    pp = c["point"]; pi = c["pixel"]; cls = c["class"]
                    vox = (int(round(pp[0] / HOLE_VOX)),
                           int(round(pp[1] / HOLE_VOX)),
                           int(round(pp[2] / HOLE_VOX)))
                    key = (cls, vox)
                    item = hole_vox.get(key)
                    if item is None:
                        item = {"frames": set(), "point": [float(v) for v in pp],
                                "class": cls, "ray_origin": [float(v) for v in Cc],
                                "ray_dir": [float(v) for v in dirs_flat[pi]],
                                "pixel": int(pi), "ray_frame": gi}
                        hole_vox[key] = item
                    item["frames"].add(gi)
            if checkpoint and ((k+1) % every == 0 or k+1 == len(matched)):
                checkpoint.save(k+1, *state_args)
            if (k + 1) % 10 == 0:
                log(f"[{tag}] {k+1}/{len(matched)} rss={memory_rss_mb()}MB "
                    f"elapsed={round(time.time()-t0)}s holes={len(hole_vox)}")

        counters["planned_frames"] = len(planned)
        if counters["valid_pixels"] == 0 or not (W > 0).any():
            raise ValueError(f"[{tag}] no positive-weight vote; refusing an empty success")
        if int(VcntValid.max(initial=0)) == 0:
            raise ValueError(f"[{tag}] every face has zero valid views; refusing an empty success")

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
        bad = ((class_cnt > VcntValid) | (VcntValid > Vcnt)
               | (Vcnt > Gcnt) | (Gcnt > len(matched)))
        if bad.any():
            raise AssertionError(f"[{tag}] evidence ordering violated on {int(bad.sum())} faces")

        direct_label, direct_support = lab_best.copy(), class_cnt.copy()
        lab_best, evi, conf_out, smoothed, class_cnt, flips_per_round, propagated_weight = \
            vote_ops.smooth_faces(
                lab_best, w_best, evi, conf_out, adj_pairs, fn,
                class_cnt=class_cnt, rounds=2, min_angle_deg=SMOOTH_MIN_ANGLE)
        for rnd, nflip in enumerate(flips_per_round):
            log(f"[{tag}] smoothing round {rnd+1}: flips={nflip}")
        assert int(((evi == 0) & (lab_best > 0)).sum()) == 0, "colored unknown found"

        attr_path = f"{OUT}/{tag}_04_mesh_attributes.npz"
        np.savez_compressed(
            attr_path,
            label_id=lab_best.astype(np.uint8),
            confidence=conf_out.astype(np.float32),
            geometry_view_count=Gcnt, matched_view_count=np.array([len(matched)], np.uint32),
            visible_view_count=Vcnt.astype(np.uint16),
            valid_view_count=VcntValid.astype(np.uint16),
            class_view_count=class_cnt.astype(np.uint16),
            evidence_type=evi.astype(np.uint8),
            direct_label_id=direct_label, direct_class_view_count=direct_support,
            smoothed=smoothed.astype(np.uint8),
            weight_best=w_best.astype(np.float32),
            propagated_weight=propagated_weight.astype(np.float32),
            classes=np.array(CLASSES),
            vocab_sha256=np.array([table.digest]),
            vocab_version=np.array([table.version]),
            face_count=np.array([Nf], np.int64),
            mesh_digest=np.array([mesh_info.get("digest") or ""]),
            class_weight=W, all_class_view_count=C,
            face_order_sha1=np.array([hashlib.sha1(F.tobytes()).hexdigest()]),
        )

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

        write_ply(f"{OUT}/{tag}_04_mesh_semantic.ply", PAL[lab_best])
        col_evi = np.zeros((Nf, 3), np.uint8)
        col_evi[evi == 1] = (60, 180, 60)
        col_evi[evi == 2] = (240, 200, 60)
        col_evi[evi == 0] = (150, 150, 150)
        write_ply(f"{OUT}/{tag}_04_mesh_evidence.ply", col_evi)

        area = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]],
                                       V[F[:, 2]] - V[F[:, 0]]), axis=1) / 2
        cnt_lab = Counter(ID2LABEL[int(i)] for i in lab_best[evi > 0])
        cnt_evi = Counter("observed" if v == 1 else ("inferred" if v == 2 else "unknown")
                          for v in evi)
        area_lab = {}
        for c in CLASSES:
            m = (lab_best == CID[c]) & (evi > 0)
            area_lab[c] = round(float(area[m].sum()), 1)
        stats = {
            "region": tag, "faces": int(Nf), "blocks": blocks,
            "vocab_profile": VOCAB_PROFILE, "vocab_version": table.version,
            "vocab_sha256": table.digest, "classes": CLASSES, "class_ids": table.ids,
            "frames": {k: int(v) for k, v in counters.items()},
            "frames_used": int(counters["valid_frames"]),
            "frames_planned": int(len(planned)), "frames_matched": int(len(matched)),
            "frame_table": FRAMES_CSV, "inference_config": inference_config,
            "adj_pairs": int(len(adj_pairs)),
            "smoothing_flips_per_round": flips_per_round,
            "smoothing_flips_total": int(sum(flips_per_round)),
            "unique_smoothed_faces": int(np.count_nonzero(smoothed)),
            "normal_gate_rejected_votes": dict(normal_rejected),
            "ray_coverage": {
                "no_first_hit_faces": int(np.count_nonzero(Gcnt == 0)),
                "first_hit_unlabelled_only_faces": int(np.count_nonzero((Gcnt > 0) & (Vcnt == 0))),
                "labelled_hit_faces": int(np.count_nonzero(Vcnt > 0)),
                "first_hit_unlabelled_only_area_m2": float(area[(Gcnt > 0) & (Vcnt == 0)].sum()),
                "no_first_hit_area_m2": float(area[Gcnt == 0].sum()),
            },
            "label_face_counts": dict(cnt_lab),
            "label_face_area_m2": area_lab,
            "evidence_counts": dict(cnt_evi),
            "observed_ratio": round(float((evi == 1).mean()), 4),
            "inferred_ratio": round(float((evi == 2).mean()), 4),
            "unknown_ratio": round(float((evi == 0).mean()), 4),
            "attributes_file": os.path.basename(attr_path),
            "face_order_sha1": hashlib.sha1(F.tobytes()).hexdigest(),
            "mesh": {"path": blocks[0] if blocks else None,
                     "digest": mesh_info.get("digest"),
                     "coordinate_frame": (mesh_info["entry"] or {}).get("coordinate_frame"),
                     "units": (mesh_info["entry"] or {}).get("units"),
                     "up_axis": (mesh_info["entry"] or {}).get("up_axis"),
                     "transform": (mesh_info["entry"] or {}).get("transform"),
                     "camera_centre_bbox_fraction": frac_inside,
                     "checkpoint_residuals_m": residuals},
            "hole_filter": {
                "margin_m": HOLE_MARGIN, "voxel_m": HOLE_VOX,
                "min_frames": HOLE_MIN_FRAMES,
                "local_ground_radius_m": LOCAL_GROUND_RADIUS,
                "local_ground_percentile": LOCAL_GROUND_PCT,
                "raw_by_class_reason": {f"{k[0]}|{k[1]}": v for k, v in hole_counts.items()},
                "kept_voxels_by_class": dict(Counter(
                    item["class"] for item in hole_vox.values()
                    if len(item["frames"]) >= HOLE_MIN_FRAMES)),
            },
        }
        stats["checkpoint"] = dict(every=every, restored=checkpoint.start if checkpoint else 0)
        if tile is not None:
            if scene.hits.sum() != counters["pixel_hits"]:
                raise ValueError("per-tile hit totals disagree with global ray count")
            stats["tiling"] = dict(width_m=float(tile), ownership="triangle centroid",
                                   occlusion="one BVH, global nearest depth",
                                   blocks=[dict(entry, hits=int(n)) for entry,n in
                                           zip(scene.entries, scene.hits)])
        json.dump(stats, open(f"{OUT}/{tag}_04_stats.json", "w"),
                  ensure_ascii=False, indent=2)

        with open(f"{OUT}/{tag}_gate_rejections.csv", "w", newline="") as f:
            wcsv = csv.writer(f)
            wcsv.writerow(["region", "gate", "class", "count"])
            for cls, cnt in sorted(normal_rejected.items()):
                wcsv.writerow([tag, "normal", cls, cnt])
            for (cls, reason), cnt in sorted(hole_counts.items()):
                wcsv.writerow([tag, "hole_" + reason, cls, cnt])
        with open(f"{OUT}/gate_rejections.csv", "w", newline="") as f:
            wcsv = csv.writer(f)
            wcsv.writerow(["region", "gate", "class", "count"])
            for cls, cnt in sorted(normal_rejected.items()):
                wcsv.writerow([tag, "normal", cls, cnt])
            for (cls, reason), cnt in sorted(hole_counts.items()):
                wcsv.writerow([tag, "hole_" + reason, cls, cnt])

        with open(f"{OUT}/{tag}_04_face_stats.csv", "w", newline="") as f:
            wcsv = csv.writer(f)
            wcsv.writerow(["class", "faces", "area_m2", "observed_faces",
                           "inferred_faces", "mean_conf", "mean_views", "mean_valid_views"])
            for c in CLASSES:
                m = (lab_best == CID[c]) & (evi > 0)
                wcsv.writerow([c, int(m.sum()), round(float(area[m].sum()), 1),
                               int(((evi == 1) & (lab_best == CID[c])).sum()),
                               int(((evi == 2) & (lab_best == CID[c])).sum()),
                               round(float(conf_out[m].mean()) if m.any() else 0.0, 4),
                               round(float(Vcnt[m].mean()) if m.any() else 0.0, 2),
                               round(float(VcntValid[m].mean()) if m.any() else 0.0, 2)])

        kept = []
        for (cls, vox), item in hole_vox.items():
            if len(item["frames"]) >= HOLE_MIN_FRAMES:
                kept.append({
                    "region": tag, "class": cls, "voxel": list(vox),
                    "ground_point": item["point"], "n_frames": len(item["frames"]),
                    "frames": sorted(item["frames"]),
                    "ray_origin": item["ray_origin"], "ray_dir": item["ray_dir"],
                    "pixel": item["pixel"], "ray_frame": item["ray_frame"],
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

        summary["regions"][tag] = {"faces": int(Nf), "stats": stats,
                                   "kept_holes": len(kept),
                                   "elapsed_s": round(time.time() - t0, 1)}
        log(f"[{tag}] done {round(time.time()-t0)}s "
            f"observed={stats['observed_ratio']} unknown={stats['unknown_ratio']} "
            f"flips={stats['smoothing_flips_total']} kept_holes={len(kept)}")
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO).decode().strip()
    except Exception:
        git_commit = "unknown"
    summary["git_commit"] = git_commit
    summary["elapsed_s"] = round(time.time() - t_all, 1)
    summary["peak_rss_mb"] = memory_rss_mb()
    json.dump(summary, open(f"{OUT}/vote_summary.json", "w"), ensure_ascii=False, indent=2)
    log(f"=== all done {round(time.time()-t_all,1)}s ===")
    return summary


def main():
    t0 = time.time()
    os.makedirs(f"{OUT}/logs", exist_ok=True)
    started = {"stage": "gate3_vote", "status": "running",
               "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
               "pid": os.getpid(), "argv": sys.argv,
               "env": {k: os.environ.get(k) for k in
                       ("GATE_DIR", "SEG_OUT", "VOTE_OUT", "FRAMES_CSV", "MESH_MANIFEST",
                        "VOTE_VOCAB", "VOTE_VOCAB_PROFILE", "VOTE_REGIONS",
                        "VOTE_TILE_M", "VOTE_CHECKPOINT_EVERY")},
               "inputs": {"seg": SEG, "gate": GATE, "frames_csv": FRAMES_CSV,
                          "mesh_manifest": MESH_MANIFEST, "vocab": VOCAB_PATH}}
    write_run_meta(OUT, CFG, "gate3_vote", inputs=started["inputs"], extra={"state": "running"})
    try:
        summary = run()
    except Exception as e:
        failure = dict(started, status="failed", error=f"{type(e).__name__}: {e}",
                       traceback=traceback.format_exc(), elapsed_s=round(time.time() - t0, 2))
        with open(f"{OUT}/vote_failure.json", "w", encoding="utf-8") as f:
            json.dump(failure, f, ensure_ascii=False, indent=2)
        write_run_meta(OUT, CFG, "gate3_vote", inputs=started["inputs"],
                       extra={"state": "failed", "error": failure["error"],
                              "failure_record": os.path.join(OUT, "vote_failure.json")})
        print(f"FAILED: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        traceback.print_exc()
        return 1
    write_run_meta(OUT, CFG, "gate3_vote", inputs=started["inputs"],
                   extra={"state": "complete", "summary": summary,
                          "elapsed_s": round(time.time() - t0, 1)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
