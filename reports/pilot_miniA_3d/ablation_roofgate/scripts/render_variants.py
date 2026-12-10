#!/usr/bin/env python3
"""Fixed-view renders for the roof-gate audit.

Two sets:
  ac/   A | C | (A!=C)          for the four stage-2 viewpoints
  acd/  A | C | D | (C!=D)      for the three stage-3 viewpoints

Full-mesh raycast, one palette (pipeline/gate3_vote.py), no point sampling.
"""
import json
import math
import os
import time

import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw, ImageFont

REPO = "/home/guo/data/南航读博/19.code/3D-Scene-Construct"
R = f"{REPO}/reports/pilot_miniA_3d/ablation_roofgate"
PILOT = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem/pilot_miniA_3d"
A_PLY = f"{PILOT}/miniA_04_mesh_semantic.ply"
NPZ = {
    "A": f"{PILOT}/miniA_04_mesh_attributes.npz",
    "C": f"{R}/ablation_C/miniA_04_mesh_attributes.npz",
    "D": f"{R}/ablation_D/miniA_04_mesh_attributes.npz",
    "C2": f"{R}/ablation_C2/miniA_04_mesh_attributes.npz",
}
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
NAMES = {i + 1: n for i, n in enumerate(CLASSES)}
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
    return np.stack([V["x"], V["y"], V["z"]], 1).astype(np.float32), F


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


def legend(d, x0, y0, keys):
    for i, cid in enumerate(keys):
        col, row = i % 10, i // 10
        x = x0 + col * 330; y = y0 + row * 30
        d.rectangle([x, y + 4, x + 16, y + 20], fill=tuple(int(t) for t in PALETTE[cid]),
                    outline=(120, 120, 120))
        d.text((x + 24, y), f"{cid:02d} {NAMES[cid]}", font=fnt(15), fill=(30, 30, 30))


def main():
    P, F = load_ply_geometry(A_PLY)
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    fn = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    labs = {k: np.load(v)["label_id"].astype(np.int64) for k, v in NPZ.items()}
    cols = {k: PALETTE[v].astype(np.float32) / 255.0 for k, v in labs.items()}
    changed_ac = labs["A"] != labs["C"]
    changed_cd = labs["C"] != labs["D"]
    changed_a2 = labs["A"] != labs["C2"]
    cd_ac = np.where(changed_ac[:, None], np.array([1.0, 0.12, 0.12], np.float32),
                     np.array([0.80, 0.80, 0.80], np.float32)).astype(np.float32)
    cd_cd = np.where(changed_cd[:, None], np.array([1.0, 0.12, 0.12], np.float32),
                     np.array([0.80, 0.80, 0.80], np.float32)).astype(np.float32)
    cd_a2 = np.where(changed_a2[:, None], np.array([1.0, 0.12, 0.12], np.float32),
                     np.array([0.80, 0.80, 0.80], np.float32)).astype(np.float32)

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh(o3d.core.Tensor(P),
                                                    o3d.core.Tensor(F.astype(np.uint32))))
    fc = P[F].mean(1)
    gm = fc[:, 2] < -100.0
    Fg = F[gm]
    scene_g = o3d.t.geometry.RaycastingScene()
    scene_g.add_triangles(o3d.t.geometry.TriangleMesh(o3d.core.Tensor(P),
                                                      o3d.core.Tensor(Fg.astype(np.uint32))))
    key = [1, 15, 19, 13, 11, 7, 9, 4, 6, 0, 8, 10, 14, 16, 17, 18, 20, 2, 3, 5]

    W, H = 1100, 825
    sets = {
        "ac2": dict(
            variants=("A", "C2"), diff=cd_a2, changed=changed_a2,
            title="mini-A 屋顶门控 C2（相对局部地面高度）· A vs C2",
            sub="C2 = building_facade_concrete 在非竖直面上需高出局部地面 >=20 m；竖直面与其余规则同 A，含 2 轮平滑",
            views=[
                dict(name="roof_top", title="① 长条楼屋顶俯视", target=np.array([211.0, 16.0, -56.0]),
                     eye=np.array([211.0, 16.0, 4.0]), up=np.array([0, 1, 0.0]), fov=38,
                     scene="full", note="屋顶高度 z≈-56…-51"),
                dict(name="feet_road", title="② 楼脚/道路交界", target=np.array([207.0, 10.0, -106.0]),
                     eye=eye_of([207.0, 10.0, -106.0], 235, 9, 48.0), up=np.array([0, 0, 1.0]),
                     fov=45, scene="full", note="C2 的目标是：这里与 A 保持一致"),
                dict(name="nw_wall", title="③ 西北角墙面（含上段）", target=np.array([193.0, 24.0, -80.0]),
                     eye=eye_of([193.0, 24.0, -80.0], 135, 30, 85.0), up=np.array([0, 0, 1.0]),
                     fov=42, scene="full", note="高处阳台/檐口是否被算作建筑"),
            ],
        ),
        "ac": dict(
            variants=("A", "C"), diff=cd_ac, changed=changed_ac,
            title="mini-A 屋顶门控对照 · A vs C",
            sub="A = 基线 miniA_04 · C = 仅把 building_facade_concrete 的法向门控取消（其余同 A，含 2 轮平滑）",
            views=[
                dict(name="roof_top", title="① 长条楼屋顶俯视", target=np.array([211.0, 16.0, -56.0]),
                     eye=np.array([211.0, 16.0, 4.0]), up=np.array([0, 1, 0.0]), fov=38,
                     scene="full", note="屋顶高度 z≈-56…-51；面积口径见 group_summary.csv"),
                dict(name="nw_wall", title="② 西北角墙面", target=np.array([193.0, 24.0, -80.0]),
                     eye=eye_of([193.0, 24.0, -80.0], 135, 30, 85.0), up=np.array([0, 0, 1.0]),
                     fov=42, scene="full", note="立面；黄色=pole，粉色=bridge"),
                dict(name="feet_road", title="③ 楼脚/道路交界", target=np.array([207.0, 10.0, -106.0]),
                     eye=eye_of([207.0, 10.0, -106.0], 235, 9, 48.0), up=np.array([0, 0, 1.0]),
                     fov=45, scene="full", note="楼脚与铺装交界；检查 C 是否把地面吸成建筑"),
                dict(name="trees_cars", title="④ 树冠/车辆区域", target=np.array([219.0, 15.5, -106.7]),
                     eye=eye_of([219.0, 15.5, -106.7], 250, 28, 42.0), up=np.array([0, 0, 1.0]),
                     fov=50, scene="ground", note="仅地面层（面中心 z<-100）"),
            ]),
        "acd": dict(
            variants=("A", "C", "D"), diff=cd_cd, changed=changed_cd,
            title="mini-A 小类共识对照 · A / C / D",
            sub="D = C + 六个小类需 ≥2 个不同帧各自投成该类，否则置 unknown（不回收）",
            views=[
                dict(name="yellow_wall", title="① 黄墙（pole 带）", target=np.array([198.0, 17.6, -60.0]),
                     eye=eye_of([198.0, 17.6, -60.0], 140, 22, 70.0), up=np.array([0, 0, 1.0]),
                     fov=42, scene="full", note="黄色=traffic_utility_pole；D 后该面应全部变黑(unknown)"),
                dict(name="pink_band", title="② 粉带（bridge 带）", target=np.array([203.0, 21.8, -56.0]),
                     eye=eye_of([203.0, 21.8, -56.0], 95, 14, 55.0), up=np.array([0, 0, 1.0]),
                     fov=40, scene="full", note="粉色=pedestrian_bridge"),
                dict(name="roof_blue", title="③ 屋顶蓝色簇（car）", target=np.array([224.6, 21.3, -55.0]),
                     eye=np.array([224.6, 21.3, -20.0]), up=np.array([0, 1, 0.0]), fov=34,
                     scene="full", note="蓝色=car，出现在楼顶平面；D 保留 cv>=2 的部分"),
            ]),
    }

    meta = dict(palette="pipeline/gate3_vote.py PALETTE", faces=int(len(labs["A"])),
                changed_ac=int(changed_ac.sum()), changed_cd=int(changed_cd.sum()),
                sets={})
    for sname, S in sets.items():
        out = f"{R}/" + {"ac2": "ablation_C2", "ac": "ablation_C", "acd": "ablation_D"}[sname] + "/views"
        os.makedirs(out, exist_ok=True)
        meta["sets"][sname] = []
        npan = len(S["variants"]) + 1
        for v in S["views"]:
            t0 = time.time()
            sc = scene if v["scene"] == "full" else scene_g
            panels, hitmask, prims = [], None, None
            for name in S["variants"]:
                arr, hit, prim = render(sc, cols[name], fn, v["eye"], v["target"], v["up"],
                                        v["fov"], W, H, shade=True)
                panels.append(arr)
                if hitmask is None:
                    hitmask, prims = hit, prim
            arrd, _, _ = render(sc, S["diff"], fn, v["eye"], v["target"], v["up"],
                                v["fov"], W, H, shade=False)
            panels.append(arrd)
            p = prims[hitmask]
            ch = int(S["changed"][p].sum()) if len(p) else 0
            frac = ch / max(len(p), 1)

            PW, PH = W, H
            canvas = Image.new("RGB", (npan * PW + (npan + 1) * 20, 1150), (255, 255, 255))
            d = ImageDraw.Draw(canvas)
            d.text((24, 16), f"{S['title']} · {v['title']}", font=fnt(30, True), fill=(15, 15, 15))
            d.text((24, 56), S["sub"], font=fnt(18), fill=(50, 50, 50))
            d.text((24, 82), f"全网格 raycast，无点云采样 · 同视角同调色板 · {v['note']}",
                   font=fnt(16), fill=(110, 60, 20))
            labels = [f"{n}" for n in S["variants"]] + \
                     [f"{S['variants'][-2]}≠{S['variants'][-1]} 的面（红）"]
            for i, (arr, lab) in enumerate(zip(panels, labels)):
                x = 20 + i * (PW + 20)
                canvas.paste(Image.fromarray(arr), (x, 112))
                d.rectangle([x, 112, x + PW, 112 + PH], outline=(180, 180, 180), width=1)
                d.text((x + 8, 112 + PH + 8), lab, font=fnt(18, True), fill=(20, 20, 20))
            d.text((20, 952), f"本视角可见面中变化占比：{100 * frac:.1f}%（{ch}/{len(p)} 像素）",
                   font=fnt(16), fill=(160, 20, 20))
            d.text((20, 982), "调色板（gate3_vote.py，未改正式配色）", font=fnt(17, True), fill=(20, 20, 20))
            legend(d, 20, 1012, key)
            d.text((20, 1108), "说明：只标标签变化，不代表精度提升或下降；黑色=unknown(0)。",
                   font=fnt(15), fill=(90, 90, 90))
            fnout = f"{out}/{v['name']}_{''.join(S['variants'])}_compare.jpg"
            canvas.save(fnout, "JPEG", quality=90, optimize=True)
            print(fnout, os.path.getsize(fnout) // 1024, "KB", round(time.time() - t0, 1), "s", flush=True)
            meta["sets"][sname].append(dict(
                name=v["name"], title=v["title"], note=v["note"],
                target=[float(x) for x in v["target"]], eye=[float(x) for x in v["eye"]],
                up=[float(x) for x in v["up"]], fov=v["fov"], scene=v["scene"],
                hit_pixels=int(len(p)), changed_pixels=ch,
                changed_fraction=round(float(frac), 6)))
    json.dump(meta, open(f"{R}/views_meta.json", "w"), ensure_ascii=False, indent=2)
    print("VIEWS_DONE")


if __name__ == "__main__":
    main()
