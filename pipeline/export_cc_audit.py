#!/usr/bin/env python3
"""Export CloudCompare-friendly vertex-RGB/normal PLYs from existing mini-A mesh.

No model rerun. Face order, face count and geometry are preserved by giving each
triangle three independent vertices (one vertex per corner) and sequential faces.
"""
import csv, json, os, sys
from collections import Counter
import numpy as np
from PIL import Image, ImageDraw, ImageFont

S = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem"
OUT = f"{S}/pilot_miniA_3d"
CC = f"{OUT}/cc_audit"
os.makedirs(CC, exist_ok=True)
SEM_PLY = f"{OUT}/miniA_04_mesh_semantic.ply"
EVI_PLY = f"{OUT}/miniA_04_mesh_evidence.ply"
ATTR = f"{OUT}/miniA_04_mesh_attributes.npz"
FB = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
FR = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
PALETTE = np.array([
    [0, 0, 0], [180, 180, 185], [120, 190, 235], [235, 180, 120],
    [110, 110, 115], [70, 70, 74], [200, 200, 205], [160, 150, 140],
    [60, 140, 60], [80, 170, 80], [110, 200, 110], [150, 130, 90],
    [110, 110, 80], [60, 110, 200], [220, 60, 60], [250, 210, 60],
    [240, 150, 40], [180, 120, 90], [140, 230, 140], [230, 120, 190],
    [120, 220, 220], [190, 190, 60]], np.uint8)
EVI_COLORS = {0: (150, 150, 150), 1: (60, 180, 60), 2: (240, 200, 60)}


def parse_ply(path):
    raw = open(path, "rb").read()
    idx = raw.find(b"end_header\n") + len(b"end_header\n")
    hdr = raw[:idx].decode("ascii", errors="ignore")
    nv = int([l for l in hdr.splitlines() if l.startswith("element vertex")][0].split()[-1])
    nf = int([l for l in hdr.splitlines() if l.startswith("element face")][0].split()[-1])
    vt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4")])
    ft = np.dtype([("n", "u1"), ("v", "<i4", (3,)), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    V = np.frombuffer(raw, dtype=vt, count=nv, offset=idx)
    F = np.frombuffer(raw, dtype=ft, count=nf, offset=idx + nv * vt.itemsize)
    P = np.stack([V["x"], V["y"], V["z"]], 1).astype(np.float64)
    faces = F["v"].astype(np.int64)
    fc = np.stack([F["r"], F["g"], F["b"]], 1).astype(np.uint8)
    return P, faces, fc, hdr


def write_vertex_ply(path, verts, normals, colors, faces):
    nv = len(verts); nf = len(faces)
    hdr = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {nv}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float nx\nproperty float ny\nproperty float nz\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        f"element face {nf}\n"
        "property list uchar int vertex_indices\n"
        "end_header\n")
    vdt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                    ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
                    ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    fdt = np.dtype([("n", "u1"), ("v", "<i4", (3,))])
    va = np.empty(nv, vdt)
    va["x"], va["y"], va["z"] = verts[:, 0], verts[:, 1], verts[:, 2]
    va["nx"], va["ny"], va["nz"] = normals[:, 0], normals[:, 1], normals[:, 2]
    va["red"], va["green"], va["blue"] = colors[:, 0], colors[:, 1], colors[:, 2]
    fa = np.empty(nf, fdt); fa["n"] = 3; fa["v"] = faces
    with open(path, "wb") as f:
        f.write(hdr.encode("ascii")); va.tofile(f); fa.tofile(f)


def read_vertex_ply(path):
    raw = open(path, "rb").read()
    idx = raw.find(b"end_header\n") + len(b"end_header\n")
    hdr = raw[:idx].decode("ascii", errors="ignore")
    nv = int([l for l in hdr.splitlines() if l.startswith("element vertex")][0].split()[-1])
    nf = int([l for l in hdr.splitlines() if l.startswith("element face")][0].split()[-1])
    vdt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                    ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
                    ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    fdt = np.dtype([("n", "u1"), ("v", "<i4", (3,))])
    V = np.frombuffer(raw, dtype=vdt, count=nv, offset=idx)
    off = idx + nv * vdt.itemsize
    F = np.frombuffer(raw, dtype=fdt, count=nf, offset=off)
    P = np.stack([V["x"], V["y"], V["z"]], 1).astype(np.float64)
    N = np.stack([V["nx"], V["ny"], V["nz"]], 1).astype(np.float64)
    C = np.stack([V["red"], V["green"], V["blue"]], 1).astype(np.uint8)
    return P, N, C, F["v"].astype(np.int64), hdr


def legend(sem_counts, evi_counts, classes, out_jpg):
    rows = [(cid, classes[cid - 1], tuple(int(v) for v in PALETTE[cid]), sem_counts.get(cid, 0))
            for cid in range(1, len(classes) + 1) if sem_counts.get(cid, 0) > 0]
    rows += [(0, "unknown", (0, 0, 0), sem_counts.get(0, 0))]
    total = sum(r[3] for r in rows)
    W = 1400; rowh = 42; ncol = 2
    H = 130 + rowh * ((len(rows) + ncol - 1) // ncol) + 150
    im = Image.new("RGB", (W, H), (250, 250, 248)); d = ImageDraw.Draw(im)
    fb = lambda s, b=True: ImageFont.truetype(FB if b else FR, s, index=0)
    d.text((28, 18), "miniA semantic_cc 类别图例（顶点 RGB / 面数 / 面占比）", font=fb(28), fill=(20, 20, 20))
    for i, (cid, name, rgb, n) in enumerate(rows):
        col = i // ((len(rows) + ncol - 1) // ncol); line = i % ((len(rows) + ncol - 1) // ncol)
        x = 34 + col * 680; y = 82 + line * rowh
        d.rectangle([x, y, x + 30, y + 27], fill=rgb)
        d.text((x + 42, y - 2), f"{name}  {rgb}  #{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}  {n:,} / {n/max(total,1)*100:.2f}%",
               font=fb(19, False), fill=(40, 40, 40))
    y0 = 82 + rowh * ((len(rows) + ncol - 1) // ncol) + 25
    d.rectangle([28, y0 - 10, W - 28, y0 + 125], outline=(180, 180, 180), width=2)
    d.text((46, y0), "evidence_cc 证据图例", font=fb(24), fill=(20, 20, 20))
    names = {0: "unknown", 1: "observed", 2: "inferred"}
    for j, et in enumerate((1, 2, 0)):
        x = 60 + j * 420; y = y0 + 45
        d.rectangle([x, y, x + 30, y + 27], fill=EVI_COLORS[et])
        d.text((x + 42, y - 2), f"{names[et]}  {EVI_COLORS[et]}  {evi_counts.get(et,0):,}",
               font=fb(19, False), fill=(40, 40, 40))
    im.save(out_jpg, "JPEG", quality=90, optimize=True)


def main():
    P, F, orig_fc, _ = parse_ply(SEM_PLY)
    _, _, orig_evi_fc, _ = parse_ply(EVI_PLY)
    z = np.load(ATTR)
    lab = z["label_id"].astype(np.uint8)
    evi = z["evidence_type"].astype(np.uint8)
    classes = [str(x) for x in z["classes"]]
    nf = len(F)
    assert len(lab) == nf and len(evi) == nf, (len(lab), nf)
    assert F.max() < len(P)
    # face normals, repeated per corner
    e1 = P[F[:, 1]] - P[F[:, 0]]; e2 = P[F[:, 2]] - P[F[:, 0]]
    fn = np.cross(e1, e2); ln = np.linalg.norm(fn, axis=1); bad = ln < 1e-12
    fn[~bad] /= ln[~bad, None]; fn[bad] = [0, 0, 1]
    Vdup = P[F].reshape(-1, 3).astype(np.float32)
    Ndup = np.repeat(fn, 3, axis=0).astype(np.float32)
    Fseq = np.arange(3 * nf, dtype=np.int64).reshape(nf, 3)
    sem_col = PALETTE[lab]
    evi_col = np.array([EVI_COLORS[int(x)] for x in evi], np.uint8)
    sem_path = f"{CC}/miniA_semantic_cc.ply"
    evi_path = f"{CC}/miniA_evidence_cc.ply"
    write_vertex_ply(sem_path, Vdup, Ndup, sem_col.repeat(3, 0), Fseq)
    write_vertex_ply(evi_path, Vdup, Ndup, evi_col.repeat(3, 0), Fseq)
    # face-center point cloud with face_id / label_id
    ctr = P[F].mean(1).astype(np.float32)
    pdt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                    ("red", "u1"), ("green", "u1"), ("blue", "u1"),
                    ("face_id", "<i4"), ("label_id", "u1")])
    pa = np.empty(nf, pdt)
    pa["x"], pa["y"], pa["z"] = ctr[:, 0], ctr[:, 1], ctr[:, 2]
    pa["red"], pa["green"], pa["blue"] = sem_col[:, 0], sem_col[:, 1], sem_col[:, 2]
    pa["face_id"] = np.arange(nf, dtype=np.int32); pa["label_id"] = lab
    pc_path = f"{CC}/miniA_face_centers_cc.ply"
    with open(pc_path, "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\n"
                 f"element vertex {nf}\n"
                 "property float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                 "property int face_id\nproperty uchar label_id\n"
                 "end_header\n").encode("ascii"))
        pa.tofile(f)
    # readback verification
    SP, SN, SC, SF, _ = read_vertex_ply(sem_path)
    EP, EN, EC, EF, _ = read_vertex_ply(evi_path)
    geom_ok = bool(np.allclose(SP.reshape(nf, 3, 3), P[F], atol=1e-5) and np.array_equal(SF, Fseq))
    face_seq_ok = bool(np.array_equal(SF, Fseq) and np.array_equal(EF, Fseq))
    sem_face = SC.reshape(nf, 3, 3)[:, 0, :]
    evi_face = EC.reshape(nf, 3, 3)[:, 0, :]
    sem_exact = bool(np.array_equal(sem_face, sem_col))
    evi_exact = bool(np.array_equal(evi_face, evi_col))
    sem_uniform = bool(np.all(SC.reshape(nf, 3, 3) == SC.reshape(nf, 3, 3)[:, :1, :]))
    evi_uniform = bool(np.all(EC.reshape(nf, 3, 3) == EC.reshape(nf, 3, 3)[:, :1, :]))
    normal_ok = bool(np.allclose(SN.reshape(nf, 3, 3), np.repeat(fn[:, None, :], 3, axis=1), atol=1e-5))
    sem_unique, sem_counts = np.unique(sem_face, axis=0, return_counts=True)
    evi_unique, evi_counts_arr = np.unique(evi_face, axis=0, return_counts=True)
    color_to_cid = {tuple(int(v) for v in PALETTE[i]): i for i in range(len(PALETTE))}
    sem_by_class = Counter()
    for color, cnt in zip(sem_unique, sem_counts):
        sem_by_class[int(color_to_cid.get(tuple(int(v) for v in color), -1))] += int(cnt)
    evi_by_type = {0: 0, 1: 0, 2: 0}
    color_to_evi = {v: k for k, v in EVI_COLORS.items()}
    for color, cnt in zip(evi_unique, evi_counts_arr):
        evi_by_type[int(color_to_evi.get(tuple(int(v) for v in color), 0))] += int(cnt)
    assert sem_exact and evi_exact and sem_uniform and evi_uniform and geom_ok and face_seq_ok and normal_ok
    assert len(sem_unique) > 1 and len(evi_unique) == 3
    assert not (len(sem_unique) == 1 and tuple(int(v) for v in sem_unique[0]) == (60, 140, 60))
    # CSV
    with open(f"{CC}/miniA_semantic_cc_legend.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["class_id", "class", "r", "g", "b", "hex", "faces", "face_ratio"])
        for cid in range(0, len(classes) + 1):
            n = sem_by_class.get(cid, 0)
            if n == 0: continue
            rgb = PALETTE[cid] if cid > 0 else PALETTE[0]
            w.writerow([cid, classes[cid - 1] if cid > 0 else "unknown", int(rgb[0]), int(rgb[1]), int(rgb[2]),
                        f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}", n, round(n / nf, 6)])
    with open(f"{CC}/miniA_evidence_cc_legend.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["evidence_type", "name", "r", "g", "b", "faces", "face_ratio"])
        names = {0: "unknown", 1: "observed", 2: "inferred"}
        for et in (0, 1, 2):
            rgb = EVI_COLORS[et]; n = evi_by_type[et]
            w.writerow([et, names[et], rgb[0], rgb[1], rgb[2], n, round(n / nf, 6)])
    legend(sem_by_class, evi_by_type, classes, f"{CC}/miniA_cc_legend.jpg")
    report = {"source_semantic": SEM_PLY, "source_evidence": EVI_PLY, "source_attributes": ATTR,
              "files": {"semantic_cc": sem_path, "evidence_cc": evi_path, "face_centers_cc": pc_path,
                        "semantic_legend_csv": f"{CC}/miniA_semantic_cc_legend.csv",
                        "evidence_legend_csv": f"{CC}/miniA_evidence_cc_legend.csv",
                        "legend_jpg": f"{CC}/miniA_cc_legend.jpg"},
              "faces": nf, "vertices_exported": int(3 * nf),
              "original_vertices": int(len(P)),
              "geometry_unchanged": geom_ok, "face_order_unchanged": face_seq_ok,
              "vertex_rgb_exact_vs_palette": sem_exact, "evidence_rgb_exact": evi_exact,
              "rgb_uniform_per_face": bool(sem_uniform and evi_uniform),
              "normals_saved_and_exact": normal_ok, "degenerate_faces": int(bad.sum()),
              "semantic_unique_colors": int(len(sem_unique)), "evidence_unique_colors": int(len(evi_unique)),
              "semantic_color_counts": {str(tuple(int(v) for v in c)): int(n) for c, n in zip(sem_unique, sem_counts)},
              "semantic_class_counts": {str(k): int(v) for k, v in sorted(sem_by_class.items())},
              "evidence_counts": evi_by_type,
              "not_single_green": bool(len(sem_unique) > 1),
              "face_center_points": int(nf)}
    json.dump(report, open(f"{CC}/cc_audit_report.json", "w"), ensure_ascii=False, indent=2)
    print("CC_AUDIT_OK", json.dumps({k: report[k] for k in ("faces","vertices_exported","geometry_unchanged",
          "vertex_rgb_exact_vs_palette","rgb_uniform_per_face","normals_saved_and_exact",
          "semantic_unique_colors","evidence_unique_colors","semantic_class_counts","evidence_counts")},
          ensure_ascii=False))


if __name__ == "__main__":
    main()
