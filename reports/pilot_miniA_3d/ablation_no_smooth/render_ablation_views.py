#!/usr/bin/env python3
"""Render fixed-view A vs B vs diff panels for the mini-A smoothing ablation.

Full-mesh raycast (no point-cloud sampling). A/B use the same palette and the
same camera. The diff panel marks faces whose final label differs (A != B).
"""
import csv
import json
import math
import os
import time

import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw, ImageFont

BASE = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem"
PILOT = f"{BASE}/pilot_miniA_3d"
OUT = f"{PILOT}/ablation_no_smooth"
VIEWS = f"{OUT}/views"
A_PLY = f"{PILOT}/miniA_04_mesh_semantic.ply"
A_NPZ = f"{PILOT}/miniA_04_mesh_attributes.npz"
B_NPZ = f"{OUT}/miniA_04_mesh_attributes.npz"
VOCAB = f"{PILOT}/gate/gate2/01_scene_vocab.json"
FB = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
FR = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"

PALETTE = np.array([
    [0, 0, 0], [180, 180, 185], [120, 190, 235], [235, 180, 120],
    [110, 110, 115], [70, 70, 74], [200, 200, 205], [160, 150, 140],
    [60, 140, 60], [80, 170, 80], [110, 200, 110], [150, 130, 90],
    [130, 110, 80], [60, 110, 200], [220, 60, 60], [250, 210, 60],
    [240, 150, 40], [180, 120, 90], [140, 230, 140], [230, 120, 190],
    [120, 220, 220], [190, 190, 60]], np.uint8)

VOCAB_JSON = json.load(open(VOCAB, encoding="utf-8"))
CLASSES = [c["label"] for c in sorted(VOCAB_JSON["classes"], key=lambda c: int(c["class_id"]))]
NAMES = {i + 1: name for i, name in enumerate(CLASSES)}
NAMES[0] = "unknown"


def fnt(size, bold=False):
    return ImageFont.truetype(FB if bold else FR, size, index=0)


def load_ply_geometry(path):
    raw = open(path, "rb").read()
    idx = raw.find(b"end_header\n") + len(b"end_header\n")
    hdr = raw[:idx].decode("ascii", "ignore")
    nv = int([l for l in hdr.splitlines() if l.startswith("element vertex")][0].split()[-1])
    nf = int([l for l in hdr.splitlines() if l.startswith("element face")][0].split()[-1])
    vt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4")])
    ft = np.dtype([("n", "u1"), ("v", "<i4", (3,)), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    V = np.frombuffer(raw, dtype=vt, count=nv, offset=idx)
    F = np.frombuffer(raw, dtype=ft, count=nf, offset=idx + nv * vt.itemsize)["v"].astype(np.int64)
    P = np.stack([V["x"], V["y"], V["z"]], 1).astype(np.float32)
    return P, F


def eye_of(target, az_deg, el_deg, d):
    a = math.radians(az_deg); e = math.radians(el_deg)
    return np.asarray(target, np.float64) + d * np.array([math.cos(e) * math.cos(a),
                                                          math.cos(e) * math.sin(a),
                                                          math.sin(e)])


def camera_rays(eye, target, up, fov_deg, W, H):
    eye = np.asarray(eye, np.float64); target = np.asarray(target, np.float64)
    up = np.asarray(up, np.float64)
    f = target - eye; f /= np.linalg.norm(f)
    r = np.cross(f, up); r /= np.linalg.norm(r)
    u = np.cross(r, f)
    aspect = W / H
    th = math.tan(math.radians(fov_deg) / 2.0)
    xs = (np.arange(W) + 0.5) / W * 2.0 - 1.0
    ys = 1.0 - (np.arange(H) + 0.5) / H * 2.0
    xx, yy = np.meshgrid(xs, ys)
    dirs = f[None, None, :] + xx[..., None] * th * aspect * r[None, None, :] + yy[..., None] * th * u[None, None, :]
    dirs /= np.linalg.norm(dirs, axis=2, keepdims=True)
    origins = np.broadcast_to(eye, dirs.shape)
    return origins.reshape(-1, 3).astype(np.float32), dirs.reshape(-1, 3).astype(np.float32)


def render(scene, colors, normals, eye, target, up, fov, W, H, shade=True):
    origins, dirs = camera_rays(eye, target, up, fov, W, H)
    rays = np.concatenate([origins, dirs], axis=1)
    ans = scene.cast_rays(o3d.core.Tensor(rays))
    prim = ans["primitive_ids"].numpy().astype(np.int64)
    t_hit = ans["t_hit"].numpy()
    hit = np.isfinite(t_hit)
    img = np.ones((W * H, 3), np.float32)
    if hit.any():
        p = prim[hit]
        if shade:
            light = np.array([-0.3, -0.4, 0.8]); light /= np.linalg.norm(light)
            sh = 0.75 + 0.25 * np.abs(normals[p] @ light)
            img[hit] = np.clip(colors[p] * sh[:, None], 0, 1)
        else:
            img[hit] = colors[p]
    return (img.reshape(H, W, 3) * 255).astype(np.uint8), hit, prim


def main():
    os.makedirs(VIEWS, exist_ok=True)
    A = np.load(A_NPZ); B = np.load(B_NPZ)
    la = A["label_id"].astype(np.int64); lb = B["label_id"].astype(np.int64)
    assert np.array_equal(A["face_order_sha1"], B["face_order_sha1"])
    P, F = load_ply_geometry(A_PLY)
    assert len(la) == len(F) == 850876

    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    fn = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    ca = PALETTE[la].astype(np.float32) / 255.0
    cb = PALETTE[lb].astype(np.float32) / 255.0
    changed = la != lb
    cd = np.where(changed[:, None], np.array([1.0, 0.12, 0.12], np.float32),
                  np.array([0.78, 0.78, 0.78], np.float32)).astype(np.float32)

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh(o3d.core.Tensor(P), o3d.core.Tensor(F.astype(np.uint32))))

    fc = P[F].mean(1)
    gmask = fc[:, 2] < -100.0
    Fg = F[gmask]
    cag = ca[gmask]; cbg = cb[gmask]; cdg = cd[gmask]; fng = fn[gmask]
    scene_g = o3d.t.geometry.RaycastingScene()
    scene_g.add_triangles(o3d.t.geometry.TriangleMesh(o3d.core.Tensor(P), o3d.core.Tensor(Fg.astype(np.uint32))))

    bb = o3d.geometry.AxisAlignedBoundingBox(P.min(0), P.max(0))
    center = np.asarray(bb.get_center()); diag = float(np.linalg.norm(bb.get_extent()))
    views = [
        dict(name="top_global", title="① 俯视全局", target=center,
             eye=center + np.array([0, 0, 0.65 * diag]), up=np.array([0, 1, 0.0]), fov=45,
             scene=scene, ca=ca, cb=cb, cd=cd, fn=fn, note="全网格；楼顶与周边地面"),
        dict(name="nw_wall", title="② 楼体西端/西北角（黄墙）", target=center,
             eye=eye_of(center, 135, 35, 0.95 * diag), up=np.array([0, 0, 1.0]), fov=45,
             scene=scene, ca=ca, cb=cb, cd=cd, fn=fn, note="西北侧斜视；黄色=pole"),
        dict(name="roof_eave", title="③ 楼顶/檐口（粉带）", target=np.array([215.0, 16.0, -75.0]),
             eye=eye_of([215, 16, -75], 0, 45, 0.55 * diag), up=np.array([0, 0, 1.0]), fov=45,
             scene=scene, ca=ca, cb=cb, cd=cd, fn=fn, note="东侧高角度；粉色=pedestrian_bridge"),
        dict(name="ground_layer", title="④ 地面道路/树冠/车辆", target=np.array([210.0, 16.0, -110.0]),
             eye=np.array([210.0, 16.0, -40.0]), up=np.array([0, 1, 0.0]), fov=45,
             scene=scene_g, ca=cag, cb=cbg, cd=cdg, fn=fng,
             note="仅保留面中心 z<-100 的地面层；中心白色=建筑占地被剔除"),
    ]

    W, H = 1100, 825
    meta = dict(views=[], palette="gate3_vote.py PALETTE", changed_faces=int(changed.sum()),
                faces=int(len(la)), note="full-mesh raycast; no point-cloud sampling")
    for v in views:
        t0 = time.time()
        arr_a, hit, prim = render(v["scene"], v["ca"], v["fn"], v["eye"], v["target"], v["up"], v["fov"], W, H, shade=True)
        arr_b, _, _ = render(v["scene"], v["cb"], v["fn"], v["eye"], v["target"], v["up"], v["fov"], W, H, shade=True)
        arr_d, _, _ = render(v["scene"], v["cd"], v["fn"], v["eye"], v["target"], v["up"], v["fov"], W, H, shade=False)
        p = prim[hit]
        ch_px = int(changed[p].sum()) if len(p) else 0
        ch_frac = float(ch_px / max(len(p), 1))
        meta["views"].append(dict(name=v["name"], title=v["title"], note=v["note"],
                                  target=[float(x) for x in v["target"]], eye=[float(x) for x in v["eye"]],
                                  up=[float(x) for x in v["up"]], fov=v["fov"],
                                  hit_pixels=int(len(p)), changed_pixels=ch_px, changed_pixel_fraction=round(ch_frac, 6)))

        # compose 3 panels
        PW, PH = 1100, 825
        canvas = Image.new("RGB", (3 * PW + 4 * 20, 1120), (255, 255, 255))
        d = ImageDraw.Draw(canvas)
        d.text((24, 16), f"mini-A 3D 消融 A vs B · {v['title']}", font=fnt(30, True), fill=(15, 15, 15))
        d.text((24, 56), "A = miniA_04（含末尾 2 轮邻接平滑） · B = 同网格/27 帧/位姿/可见性/法向门控/投票权重，仅关闭 2 轮平滑",
               font=fnt(18), fill=(50, 50, 50))
        d.text((24, 82), f"全网格 raycast，无点云采样 · 同视角同调色板 · {v['note']} · 面数/面积统计以完整 850,876 面为准",
               font=fnt(16), fill=(110, 60, 20))
        for i, (arr, lab) in enumerate(((arr_a, "A 原始（含平滑）"), (arr_b, "B 不平滑"), (arr_d, "A≠B 的面（红）；灰=相同"))):
            x = 20 + i * (PW + 20)
            canvas.paste(Image.fromarray(arr), (x, 112))
            d.rectangle([x, 112, x + PW, 112 + PH], outline=(180, 180, 180), width=1)
            d.text((x + 8, 112 + PH + 8), lab, font=fnt(18, True), fill=(20, 20, 20))
        d.text((20 + 2 * (PW + 20) + 8, 112 + PH + 8),
               f"本视角可见面中 A≠B：{100 * ch_frac:.1f}%", font=fnt(16), fill=(160, 20, 20))

        # legend (key classes, two rows)
        key = [1, 15, 19, 13, 11, 7, 9, 4, 6, 0, 8, 10, 14, 16, 17, 18, 20, 2, 3, 5]
        d.text((20, 1000), "调色板（gate3_vote.py；未改正式配色）", font=fnt(17, True), fill=(20, 20, 20))
        for i, cid in enumerate(key):
            col, row = i % 10, i // 10
            x = 20 + col * 330
            y = 1030 + row * 30
            d.rectangle([x, y + 4, x + 16, y + 20], fill=tuple(int(t) for t in PALETTE[cid]), outline=(120, 120, 120))
            d.text((x + 24, y), f"{cid:02d} {NAMES[cid]}", font=fnt(15), fill=(30, 30, 30))
        d.text((20, 1090), "说明：A/B 为同一投票结果的平滑前/后；A≠B 红图只标最终标签变化，不代表精度提升或下降。",
               font=fnt(15), fill=(90, 90, 90))

        fnout = f"{VIEWS}/{v['name']}_AB_compare.jpg"
        canvas.save(fnout, "JPEG", quality=91, optimize=True)
        Image.fromarray(arr_a).save(f"{VIEWS}/{v['name']}_A.jpg", "JPEG", quality=92, optimize=True)
        Image.fromarray(arr_b).save(f"{VIEWS}/{v['name']}_B.jpg", "JPEG", quality=92, optimize=True)
        Image.fromarray(arr_d).save(f"{VIEWS}/{v['name']}_diff.jpg", "JPEG", quality=92, optimize=True)
        print(fnout, os.path.getsize(fnout) // 1024, "KB", round(time.time() - t0, 2), "s", flush=True)

    json.dump(meta, open(f"{VIEWS}/view_meta.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("VIEWS_DONE", VIEWS, flush=True)


if __name__ == "__main__":
    main()
