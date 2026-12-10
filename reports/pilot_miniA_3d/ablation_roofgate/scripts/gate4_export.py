#!/usr/bin/env python3
"""Gate 4 导出：C2D 语义 → 按 EM 材质切分子网格 + unknown 几何分流 + 核对表。

规则（用户 2026-12-10 决定）：
  观测/推断面：按词表 default_em_material 切 6 类 ITU 材质（水体单独占位，自定义材质）。
  unknown 拆两个独立回退子网格，不混进正式材质网格：
    unknown_wall_or_high : |nz| < 0.5 或 z >= local_ground + 2.5 m  → itu_concrete
    unknown_low_flat     : 其余（低处，|nz| >= 0.5，含 0.5–0.8 中间带）→ itu_medium_dry_ground

输出：
  gate4/export_manifest.csv     每个子网格一行：材质、面数、面积、证据拆分
  gate4/unknown_split.csv       unknown 按几何分流的明细
  gate4/class_to_submesh.csv    20 类 → 子网格
  gate4/manifest.json           规则、输入 sha、总计、校验
  gate4/meshes/*.ply            子网格（--write 时）
  gate4/miniA_C2D_scene.xml     Sionna/Mitsuba 场景模板（--write 时）
"""
import argparse
import csv
import hashlib
import json
import os
import numpy as np

REPO = "/home/guo/data/南航读博/19.code/3D-Scene-Construct"
R = f"{REPO}/reports/pilot_miniA_3d/ablation_roofgate"
PILOT = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem/pilot_miniA_3d"
OBJ = f"{PILOT}/terra/MINIA/MINIA.obj"
NPZ = f"{R}/ablation_C2_D/miniA_04_mesh_attributes.npz"
VOCAB = f"{PILOT}/gate/gate2/01_scene_vocab.json"
OUT = f"{R}/gate4"
GROUND_CELL = 2.0
GROUND_RADIUS = 25.0
HIGH_M = 2.5


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def lean_obj(path):
    V, F = [], []
    for line in open(path, "r", errors="ignore"):
        if line[:2] == "v ":
            a = line.split(); V.append((float(a[1]), float(a[2]), float(a[3])))
        elif line[:2] == "f ":
            a = line.split()
            F.append((int(a[1].split("/")[0]) - 1, int(a[2].split("/")[0]) - 1, int(a[3].split("/")[0]) - 1))
    return np.asarray(V, np.float64), np.asarray(F, np.int64)


def local_ground(fc, cell=GROUND_CELL, radius_m=GROUND_RADIUS):
    """与 vote_variant.py 完全一致：2 m 栅格最小 z → 邻域填充 → 3×3 中值 → 半径内最小值。"""
    x0, y0 = float(fc[:, 0].min()), float(fc[:, 1].min())
    nx = int(np.ceil((fc[:, 0].max() - x0) / cell)) + 1
    ny = int(np.ceil((fc[:, 1].max() - y0) / cell)) + 1
    ix = np.clip(((fc[:, 0] - x0) / cell).astype(int), 0, nx - 1)
    iy = np.clip(((fc[:, 1] - y0) / cell).astype(int), 0, ny - 1)
    g = np.full((nx, ny), np.inf)
    np.minimum.at(g, (ix, iy), fc[:, 2])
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
    st = np.stack([np.roll(np.roll(g, dx, 0), dy, 1) for dx in (-1, 0, 1) for dy in (-1, 0, 1)])
    g = np.median(st, axis=0)
    r = max(1, int(round(radius_m / cell)))
    pad = np.pad(g, r, mode="edge")
    out = np.full_like(g, np.inf)
    for dx in range(-r, r + 1):
        for dy in range(-r, r + 1):
            out = np.minimum(out, pad[r + dx:r + dx + nx, r + dy:r + dy + ny])
    return out[ix, iy]


def write_ply(path, V, F):
    with open(path, "wb") as f:
        f.write(b"ply\nformat binary_little_endian 1.0\n")
        f.write(f"element vertex {len(V)}\n".encode())
        f.write(b"property float x\nproperty float y\nproperty float z\n")
        f.write(f"element face {len(F)}\n".encode())
        f.write(b"property list uchar int vertex_indices\n")
        f.write(b"end_header\n")
        f.write(V.astype(np.float32).tobytes())
        idx = F.astype("<i4")
        dt = np.dtype([("n", "u1"), ("v", "<i4", (3,))])
        data = np.empty(len(F), dt); data["n"] = 3; data["v"] = idx
        f.write(data.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="写 PLY 子网格与场景 XML")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    vocab = json.load(open(VOCAB, encoding="utf-8"))
    classes = [c["label"] for c in sorted(vocab["classes"], key=lambda c: c["class_id"])]
    EM = {c["label"]: c["default_em_material"] for c in vocab["classes"]}
    V, F = lean_obj(OBJ)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    area = np.linalg.norm(fn, axis=1) / 2
    n = fn / np.maximum(np.linalg.norm(fn, axis=1)[:, None], 1e-12)
    nz = np.abs(n[:, 2])
    fc = V[F].mean(1)
    zrel = fc[:, 2] - local_ground(fc)

    z = np.load(NPZ)
    lab = z["label_id"].astype(np.int32)
    evi = z["evidence_type"].astype(np.int32)
    assert len(lab) == len(F)

    # 材质键
    key = np.empty(len(F), dtype=object)
    for i, c in enumerate(classes):
        key[lab == i + 1] = EM[c]
    is_unk = lab == 0
    unk_high = is_unk & ((nz < 0.5) | (zrel >= HIGH_M))
    unk_low = is_unk & ~unk_high
    key[unk_high] = "unknown_wall_or_high"
    key[unk_low] = "unknown_low_flat"

    # 水体单独占位（mini-A 当前为 0 面）
    SUBMESHES = [
        ("itu_concrete", "itu_concrete", "observed class → default_em_material"),
        ("itu_glass", "itu_glass", "observed class → default_em_material"),
        ("itu_metal", "itu_metal", "observed class → default_em_material"),
        ("itu_wood", "itu_wood", "observed class → default_em_material"),
        ("itu_medium_dry_ground", "itu_medium_dry_ground", "observed class → default_em_material"),
        ("itu_very_dry_ground", "itu_very_dry_ground", "observed class → default_em_material"),
        ("itu_water", "custom_water_placeholder", "水面占位，Gate 4 用自定义 RadioMaterial，暂不套 wet_ground"),
        ("unknown_wall_or_high", "unknown_wall_or_high(itu_type=concrete)",
         "unknown 回退：|nz|<0.5 或 z>=ground+2.5 m；独立材质名，便于一键切换"),
        ("unknown_low_flat", "unknown_low_flat(itu_type=medium_dry_ground)",
         "unknown 回退：低处 |nz|>=0.5（含 0.5–0.8 中间带）；独立材质名"),
    ]

    rows = []
    tot_f = tot_a = 0
    for name, mat, note in SUBMESHES:
        m = key == name
        if name == "itu_water":
            m = np.zeros(len(F), bool)
        rows.append(dict(submesh=name, radio_material=mat, note=note,
                         faces=int(m.sum()), area_m2=round(float(area[m].sum()), 2),
                         pct_area=round(100 * float(area[m].sum() / area.sum()), 3),
                         observed=int((m & (evi == 1)).sum()),
                         inferred=int((m & (evi == 2)).sum()),
                         unknown=int((m & (evi == 0)).sum()),
                         classes=";".join(sorted({classes[lab[i] - 1]
                                                   for i in np.flatnonzero(m) if lab[i] > 0}))))
        tot_f += int(m.sum()); tot_a += float(area[m].sum())

    assert tot_f == len(F), (tot_f, len(F))
    assert abs(tot_a - area.sum()) < 1e-6, (tot_a, area.sum())

    with open(f"{OUT}/export_manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    # unknown 分流明细
    bands = [
        ("|nz|<0.5（竖直/斜）", unk_high & (nz < 0.5), "unknown_wall_or_high", "itu_concrete"),
        ("z>=ground+2.5（高处）", unk_high & (nz >= 0.5), "unknown_wall_or_high", "itu_concrete"),
        ("低处 |nz|>=0.8（平）", unk_low & (nz >= 0.8), "unknown_low_flat", "itu_medium_dry_ground"),
        ("低处 0.5<=|nz|<0.8（中间带）", unk_low & (nz < 0.8), "unknown_low_flat", "itu_medium_dry_ground"),
    ]
    with open(f"{OUT}/unknown_split.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["band", "faces", "area_m2", "submesh", "default_material"])
        for nm, m, sm, mt in bands:
            w.writerow([nm, int(m.sum()), round(float(area[m].sum()), 2), sm, mt])
        w.writerow(["合计", int(is_unk.sum()), round(float(area[is_unk].sum()), 2), "", ""])

    # 类 → 子网格
    with open(f"{OUT}/class_to_submesh.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class_id", "class", "default_em_material", "submesh", "faces", "area_m2"])
        for i, c in enumerate(classes, 1):
            m = lab == i
            w.writerow([i, c, EM[c], EM[c], int(m.sum()), round(float(area[m].sum()), 2)])
        w.writerow([0, "unknown", "—", "unknown_wall_or_high / unknown_low_flat",
                    int(is_unk.sum()), round(float(area[is_unk].sum()), 2)])

    # JSON
    man = dict(
        source_npz=os.path.relpath(NPZ, REPO), npz_sha256=sha256(NPZ),
        mesh=os.path.relpath(OBJ, REPO), mesh_sha256=sha256(OBJ),
        vocab_sha256=sha256(VOCAB),
        faces=int(len(F)), area_m2=round(float(area.sum()), 2),
        rules=dict(high_m=HIGH_M, ground_cell_m=GROUND_CELL, ground_radius_m=GROUND_RADIUS,
                   unknown_split="|nz|<0.5 or z>=local_ground+2.5 → unknown_wall_or_high; "
                                 "else → unknown_low_flat (includes 0.5<=|nz|<0.8 band)"),
        submeshes=rows,
        totals=dict(submesh_faces=tot_f, submesh_area_m2=round(tot_a, 2)),
    )
    json.dump(man, open(f"{OUT}/manifest.json", "w"), ensure_ascii=False, indent=2)

    print(json.dumps([{k: r[k] for k in ("submesh", "radio_material", "faces", "area_m2", "pct_area")}
                      for r in rows], ensure_ascii=False, indent=1))

    if a.write:
        mdir = f"{OUT}/meshes"; os.makedirs(mdir, exist_ok=True)
        shapes = []
        for name, mat, _ in SUBMESHES:
            m = key == name
            if not m.any():
                continue
            f_idx = F[m]
            uniq, inv = np.unique(f_idx, return_inverse=True)
            vv = V[uniq].astype(np.float32)
            ff = inv.reshape(-1, 3).astype(np.int64)
            p = f"{mdir}/{name}.ply"
            write_ply(p, vv, ff)
            shapes.append((name, mat, os.path.basename(p), len(vv), len(ff)))
            print("wrote", p, len(ff), "faces", round(os.path.getsize(p) / 1024, 1), "KB")
        ITU_OF = {"unknown_wall_or_high": "concrete",
                  "unknown_low_flat": "medium_dry_ground"}
        with open(f"{OUT}/miniA_C2D_scene.xml", "w", encoding="utf-8") as f:
            f.write('<scene version="3.0.0">\n')
            for name, mat, fnm, nv, nf in shapes:
                f.write(f'  <!-- {name}: {nf} faces -->\n')
                f.write(f'  <shape type="ply" id="sm_{name}">\n')
                f.write(f'    <string name="filename" value="meshes/{fnm}"/>\n')
                if name in ITU_OF:
                    f.write(f'    <bsdf type="itu-radio-material" id="mat-{name}">'
                            f'<string name="type" value="{ITU_OF[name]}"/></bsdf>\n')
                elif name == "itu_water":
                    f.write('    <bsdf type="itu-radio-material" id="mat-itu_water_placeholder">'
                            '<string name="type" value="wet_ground"/></bsdf>\n')
                else:
                    f.write(f'    <bsdf type="diffuse" id="mat-{name}"/>\n')
                f.write('  </shape>\n')
            f.write('</scene>\n')
        print("wrote", f"{OUT}/miniA_C2D_scene.xml")


if __name__ == "__main__":
    main()
