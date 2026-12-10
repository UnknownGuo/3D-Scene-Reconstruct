#!/usr/bin/env python3
"""Full-A Gate 4 export: C2D attributes -> EM submeshes + unknown split + Sionna XML.

Block order and face order are identical to pipeline/gate3_vote.py:load_region
(need_blocks.txt order, per-block concatenation), so label_id lines up 1:1.
"""
import argparse
import csv
import hashlib
import json
import os
import sys

import numpy as np

REPO = "/home/guo/data/南航读博/19.code/3D-Scene-Construct"
S = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem"
TERRA = "/home/guo/data3/mea_0910_data/丽水/1_原始数据/倾斜摄影_小区模型/models_高分辨率/pc/0/terra_obj"
VOCAB = f"{S}/gate2/01_scene_vocab.json"
NEED = f"{S}/gate3/need_blocks.txt"
HIGH_M = 2.5
GROUND_CELL = 2.0
GROUND_RADIUS = 25.0

SUBMESH_ORDER = [
    ("itu_concrete", "itu_concrete", "concrete"),
    ("itu_glass", "itu_glass", "glass"),
    ("itu_metal", "itu_metal", "metal"),
    ("itu_wood", "itu_wood", "wood"),
    ("itu_medium_dry_ground", "itu_medium_dry_ground", "medium_dry_ground"),
    ("itu_very_dry_ground", "itu_very_dry_ground", "very_dry_ground"),
]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def lean_obj(path):
    verts, faces = [], []
    with open(path, "r", errors="ignore") as f:
        for line in f:
            t = line[:2]
            if t == "v ":
                a = line.split()
                verts.append((float(a[1]), float(a[2]), float(a[3])))
            elif t == "f ":
                a = line.split()
                faces.append((int(a[1].split("/")[0]) - 1,
                              int(a[2].split("/")[0]) - 1,
                              int(a[3].split("/")[0]) - 1))
    return np.asarray(verts, np.float32), np.asarray(faces, np.int32)


def load_region(tag):
    blocks = [l.split()[1] for l in open(NEED) if l.split() and l.split()[0] == tag]
    Vs, Fs, off = [], [], 0
    for b in blocks:
        Vb, Fb = lean_obj(f"{TERRA}/{b}/{b}.obj")
        Vs.append(Vb)
        Fs.append(Fb + off)
        off += len(Vb)
        print(f"  {b}: {len(Fb)} faces", flush=True)
    return blocks, np.vstack(Vs), np.vstack(Fs).astype(np.int64)


def local_ground(fc, cell=GROUND_CELL, radius_m=GROUND_RADIUS):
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
        acc = np.zeros_like(g)
        cnt = np.zeros_like(g)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                sh = np.roll(np.roll(g, dx, 0), dy, 1)
                ok = np.isfinite(sh)
                acc[ok] += sh[ok]
                cnt[ok] += 1
        upd = inv & (cnt > 0)
        if not upd.any():
            break
        g[upd] = acc[upd] / cnt[upd]
    st = np.stack([np.roll(np.roll(g, dx, 0), dy, 1)
                   for dx in (-1, 0, 1) for dy in (-1, 0, 1)])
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
        data = np.empty(len(F), dt)
        data["n"] = 3
        data["v"] = idx
        f.write(data.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", default="A")
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scene", default="fullA_C2D_scene.xml")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    print("[1/4] loading mesh blocks", flush=True)
    blocks, V, F = load_region(a.region)
    print(f"  faces={len(F)} verts={len(V)}", flush=True)

    print("[2/4] geometry", flush=True)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    flen = np.linalg.norm(fn, axis=1)
    area = flen / 2.0
    n = fn / np.maximum(flen[:, None], 1e-12)
    nz = np.abs(n[:, 2])
    fc = V[F].mean(1)
    zrel = fc[:, 2].astype(np.float64) - local_ground(fc)

    z = np.load(a.npz)
    lab = z["label_id"].astype(np.int32)
    evi = z["evidence_type"].astype(np.int32)
    assert len(lab) == len(F), (len(lab), len(F))

    vocab = json.load(open(VOCAB, encoding="utf-8"))
    classes = [c["label"] for c in vocab["classes"]]
    EM = {c["label"]: c["default_em_material"] for c in vocab["classes"]}

    key = np.empty(len(F), dtype=object)
    for i, c in enumerate(classes):
        m = lab == i + 1
        if m.any():
            key[m] = EM[c]
    is_unk = lab == 0
    unk_high = is_unk & ((nz < 0.5) | (zrel >= HIGH_M))
    unk_low = is_unk & ~unk_high
    key[unk_high] = "unknown_wall_or_high"
    key[unk_low] = "unknown_low_flat"
    is_water = key == "itu_water"

    rows = []
    tot_f = tot_a = 0.0
    for name, mat, itu in SUBMESH_ORDER:
        m = key == name
        rows.append(dict(submesh=name, radio_material=mat, itu_type=itu,
                         faces=int(m.sum()), area_m2=round(float(area[m].sum()), 2),
                         pct_area=round(100 * float(area[m].sum() / area.sum()), 4),
                         observed=int((m & (evi == 1)).sum()),
                         inferred=int((m & (evi == 2)).sum()),
                         unknown_faces=int((m & (evi == 0)).sum()),
                         classes=";".join(sorted({classes[lab[i] - 1]
                                                   for i in np.flatnonzero(m) if lab[i] > 0}))))
        tot_f += int(m.sum())
        tot_a += float(area[m].sum())
    for name, itu in (("itu_water", "custom_water"), ("unknown_wall_or_high", "concrete"),
                      ("unknown_low_flat", "medium_dry_ground")):
        m = key == name
        rows.append(dict(submesh=name, radio_material=name, itu_type=itu,
                         faces=int(m.sum()), area_m2=round(float(area[m].sum()), 2),
                         pct_area=round(100 * float(area[m].sum() / area.sum()), 4),
                         observed=int((m & (evi == 1)).sum()),
                         inferred=int((m & (evi == 2)).sum()),
                         unknown_faces=int((m & (evi == 0)).sum()),
                         classes=";".join(sorted({classes[lab[i] - 1]
                                                   for i in np.flatnonzero(m) if lab[i] > 0}))))
        tot_f += int(m.sum())
        tot_a += float(area[m].sum())

    assert tot_f == len(F), (tot_f, len(F))
    assert abs(tot_a - float(area.sum())) < 1.0, (tot_a, float(area.sum()))

    with open(f"{a.out}/export_manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    bands = [
        ("|nz|<0.5 vertical/oblique", unk_high & (nz < 0.5)),
        ("z>=ground+2.5 high", unk_high & (nz >= 0.5)),
        ("low |nz|>=0.8 flat", unk_low & (nz >= 0.8)),
        ("low 0.5<=|nz|<0.8 band", unk_low & (nz < 0.8)),
    ]
    with open(f"{a.out}/unknown_split.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["band", "faces", "area_m2", "submesh", "default_material"])
        for nm, m in bands:
            sm = "unknown_wall_or_high" if "high" in nm or "vertical" in nm else "unknown_low_flat"
            w.writerow([nm, int(m.sum()), round(float(area[m].sum()), 2), sm,
                        "itu_concrete" if sm == "unknown_wall_or_high" else "itu_medium_dry_ground"])
        w.writerow(["total", int(is_unk.sum()), round(float(area[is_unk].sum()), 2), "", ""])

    with open(f"{a.out}/class_to_submesh.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class_id", "class", "default_em_material", "submesh", "faces", "area_m2"])
        for i, c in enumerate(classes, 1):
            m = lab == i
            w.writerow([i, c, EM[c], EM[c], int(m.sum()), round(float(area[m].sum()), 2)])
        w.writerow([0, "unknown", "-", "unknown_wall_or_high / unknown_low_flat",
                    int(is_unk.sum()), round(float(area[is_unk].sum()), 2)])

    man = dict(region=a.region, source_npz=a.npz, npz_sha256=sha256(a.npz),
               blocks=blocks, faces=int(len(F)), vertices=int(len(V)),
               area_m2=round(float(area.sum()), 2),
               rules=dict(high_m=HIGH_M, ground_cell_m=GROUND_CELL, ground_radius_m=GROUND_RADIUS,
                          unknown_split="|nz|<0.5 or z>=local_ground+2.5 -> wall_or_high; else low_flat"),
               local_ground=dict(p1=round(float(np.percentile(zrel, 1)), 2),
                                 p50=round(float(np.percentile(zrel, 50)), 2),
                                 p99=round(float(np.percentile(zrel, 99)), 2)),
               submeshes=rows, totals=dict(faces=tot_f, area_m2=round(tot_a, 2)))
    json.dump(man, open(f"{a.out}/manifest.json", "w"), ensure_ascii=False, indent=2)

    print(json.dumps([{k: r[k] for k in ("submesh", "faces", "area_m2", "pct_area")} for r in rows],
                     ensure_ascii=False, indent=1))

    if not a.write:
        return
    mdir = f"{a.out}/meshes"
    os.makedirs(mdir, exist_ok=True)
    shapes = []
    for name, mat, itu in SUBMESH_ORDER + [("itu_water", "itu_water", "water"),
                                           ("unknown_wall_or_high", "unknown_wall_or_high", "concrete"),
                                           ("unknown_low_flat", "unknown_low_flat", "medium_dry_ground")]:
        m = key == name
        if not m.any():
            continue
        f_idx = F[m]
        uniq, inv = np.unique(f_idx, return_inverse=True)
        vv = V[uniq].astype(np.float32)
        ff = inv.reshape(-1, 3).astype(np.int64)
        p = f"{mdir}/{name}.ply"
        write_ply(p, vv, ff)
        shapes.append((name, itu, os.path.basename(p), len(vv), len(ff)))
        print("wrote", p, len(ff), "faces", round(os.path.getsize(p) / 1024 / 1024, 1), "MB", flush=True)
        del f_idx, uniq, inv, vv, ff

    with open(f"{a.out}/{a.scene}", "w", encoding="utf-8") as f:
        f.write('<scene version="3.0.0">\n')
        for name, itu, fnm, nv, nf in shapes:
            f.write(f'  <!-- {name}: {nf} faces, {nv} vertices -->\n')
            f.write(f'  <shape type="ply" id="sm_{name}">\n')
            f.write(f'    <string name="filename" value="meshes/{fnm}"/>\n')
            if name == "itu_water":
                f.write('    <bsdf type="radio-material" id="mat-water_placeholder">\n'
                        '      <float name="relative_permittivity" value="78.0"/>\n'
                        '      <float name="conductivity" value="1.0"/>\n'
                        '    </bsdf>\n')
            else:
                f.write(f'    <bsdf type="itu-radio-material" id="mat-{name}">'
                        f'<string name="type" value="{itu}"/></bsdf>\n')
            f.write('  </shape>\n')
        f.write('</scene>\n')
    print("wrote", f"{a.out}/{a.scene}")


if __name__ == "__main__":
    main()
