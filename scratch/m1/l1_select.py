#!/usr/bin/env python3
"""M1/L1 region selection (read-only analysis).

Inputs: A-region COLMAP sparse model, full-A d10 mesh, frozen frames.csv split.
Outputs: candidate building clusters ranked by multi-sector train coverage,
a chosen L1 region, fusion(train) image list, holdout(val) list, topview PNG.
"""
import csv
import json
import os
import struct
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "pipeline"))
import mesh_io  # noqa: E402

MODEL = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/sfm_branch/gate1/outA_prior/0"
MESH = "/home/guo/data2/colmap_dense/fullA_mesh_d10.ply"
FRAMES = "/home/guo/data2/colmap_dense/m1/frames.csv"
OUT = "/home/guo/data2/colmap_dense/m1"

CELL = 2.5          # m, analysis grid
X0, X1, Y0, Y1 = -340.0, 220.0, -15.0, 480.0   # A-region bbox (model coords)
TALL_M = 12.0       # meters above ground => building candidate
MIN_BLOB_M2 = 300.0
VIEW_DIST = 140.0   # camera-to-region max distance
VIEW_COS = np.cos(np.deg2rad(60.0))


def qvec2rotmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
        [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
        [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y],
    ])


def read_images_bin_light(path):
    """images.bin -> {name: (C, view_dir)}; skips POINTS2D payload."""
    out = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            f.read(4)                       # image_id
            q = struct.unpack("<4d", f.read(32))
            t = np.array(struct.unpack("<3d", f.read(24)))
            f.read(4)                       # camera_id
            name = b""
            while True:
                c = f.read(1)
                if not c or c == b"\x00":
                    break
                name += c
            npts = struct.unpack("<Q", f.read(8))[0]
            f.read(24 * npts)               # x,y,point3D_id per point
            R = qvec2rotmat(q)
            C = -(R.T @ t)
            view = R[2, :]                  # camera +z axis in world
            out[name.decode()] = (C, view / np.linalg.norm(view))
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    split = {}
    with open(FRAMES, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            split[row["filename"]] = row["split"]

    poses = read_images_bin_light(os.path.join(MODEL, "images.bin"))
    assert len(poses) == 1451, f"expected 1451 registered images, got {len(poses)}"

    # sanity anchor vs reports/audit_20261214_r2 target_selected.csv
    ref = poses.get("DJI_20260730091227_0715.JPG")
    print("anchor C(DJI_..._0715) =", np.round(ref[0], 1), "(expect ~[43.3, 388.5, 0.0])")

    mesh = mesh_io.load_mesh(MESH, allow_degenerate=True)
    V = np.asarray(mesh["vertices"], np.float64)
    V = V[np.all(np.isfinite(V), axis=1)]
    V = V[(V[:, 0] >= X0) & (V[:, 0] <= X1) & (V[:, 1] >= Y0) & (V[:, 1] <= Y1)]
    V = V[(V[:, 2] > -130.0) & (V[:, 2] < -20.0)]   # drop high debris above roofs

    nx = int((X1 - X0) / CELL) + 1
    ny = int((Y1 - Y0) / CELL) + 1
    ix = np.clip(((V[:, 0] - X0) / CELL).astype(int), 0, nx - 1)
    iy = np.clip(((V[:, 1] - Y0) / CELL).astype(int), 0, ny - 1)
    zmax = np.full((ny, nx), -np.inf)
    np.maximum.at(zmax, (iy, ix), V[:, 2])
    zmax[zmax == -np.inf] = np.nan

    ground0 = np.nanpercentile(zmax, 30)
    low = zmax[np.isfinite(zmax) & (zmax < ground0 + 10.0)]
    ground = float(np.median(low))
    print(f"ground={ground:.1f} m (ground0={ground0:.1f})")

    tall = np.isfinite(zmax) & (zmax > ground + TALL_M)
    print(f"tall cells: {int(tall.sum())} / {tall.size}")

    # connected blobs: self-contained two-pass union-find (4-connectivity)
    def label_mask(mask):
        ny, nx = mask.shape
        labels = np.zeros((ny, nx), dtype=np.int64)
        parent = [0]

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        nxt = 0
        for iy in range(ny):
            row = mask[iy]
            up_row = labels[iy - 1] if iy > 0 else None
            for ix in np.flatnonzero(row):
                up = int(up_row[ix]) if up_row is not None else 0
                left = int(labels[iy, ix - 1]) if ix > 0 else 0
                cand = [l for l in (up, left) if l]
                if not cand:
                    nxt += 1
                    parent.append(nxt)
                    labels[iy, ix] = nxt
                else:
                    roots = [find(l) for l in cand]
                    m = min(roots)
                    labels[iy, ix] = m
                    for r in roots:
                        parent[r] = m
        roots = np.array([find(int(l)) for l in labels[mask]])
        labels[mask] = roots
        return labels, nxt

    lab, nlab = label_mask(tall)
    blobs = []
    for lid in np.unique(lab[tall]):
        if lid == 0:
            continue
        ys, xs = np.where(lab == lid)
        if ys.size * CELL * CELL < MIN_BLOB_M2:
            continue
        wz = zmax[ys, xs]
        blobs.append(dict(
            cx=X0 + (xs.mean() + 0.5) * CELL,
            cy=Y0 + (ys.mean() + 0.5) * CELL,
            x0=X0 + xs.min() * CELL, x1=X0 + (xs.max() + 1) * CELL,
            y0=Y0 + ys.min() * CELL, y1=Y0 + (ys.max() + 1) * CELL,
            area_m2=float(ys.size * CELL * CELL),
            h=float(wz.max() - ground),
        ))

    blobs.sort(key=lambda b: -b["area_m2"])
    print(f"blobs(>= {MIN_BLOB_M2:.0f} m2): {len(blobs)}")
    for b in blobs[:12]:
        print(f"  blob cx={b['cx']:7.1f} cy={b['cy']:7.1f} area={b['area_m2']:7.0f} h={b['h']:5.1f}")

    tallest = max(blobs, key=lambda b: b["h"])
    print(f"tallest blob (id18 candidate): cx={tallest['cx']:.1f} cy={tallest['cy']:.1f} h={tallest['h']:.1f}")

    def near_tallest(b):
        return np.hypot(b["cx"] - tallest["cx"], b["cy"] - tallest["cy"]) < 70.0

    ok = [b for b in blobs if 14.0 <= b["h"] <= 62.0 and b["area_m2"] <= 6000.0 and not near_tallest(b)]

    # group blobs by proximity (union-find on center distance <= 90 m)
    parent = list(range(len(ok)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(len(ok)):
        for j in range(i + 1, len(ok)):
            if np.hypot(ok[i]["cx"] - ok[j]["cx"], ok[i]["cy"] - ok[j]["cy"]) <= 90.0:
                parent[find(i)] = find(j)
    groups = {}
    for i, b in enumerate(ok):
        groups.setdefault(find(i), []).append(b)

    candidates = []
    for g in groups.values():
        if len(g) < 2:
            continue
        gx0 = min(b["x0"] for b in g) - 18
        gx1 = max(b["x1"] for b in g) + 18
        gy0 = min(b["y0"] for b in g) - 18
        gy1 = max(b["y1"] for b in g) + 18
        if (gx1 - gx0) * (gy1 - gy0) > 160 * 160:
            gx0, gx1 = np.clip([gx0, gx1], None, None)
        cx, cy = (gx0 + gx1) / 2, (gy0 + gy1) / 2
        target = np.array([cx, cy, ground + 12.0])
        quad = {k: {"train": 0, "val": 0, "test": 0} for k in "NESW"}
        viewers = []
        for name, (C, d) in poses.items():
            p = np.array([np.clip(C[0], gx0, gx1), np.clip(C[1], gy0, gy1), target[2]])
            to = p - C
            dist = np.linalg.norm(to)
            if dist > VIEW_DIST:
                continue
            if float(d @ to / max(dist, 1e-9)) < VIEW_COS:
                continue
            az = np.degrees(np.arctan2(C[0] - cx, C[1] - cy))  # bearing cam->region N=0
            if az < 0:
                az += 360.0
            k = "NESW"[int(((az + 45.0) % 360.0) // 90.0) % 4]
            s = split.get(name, "?")
            quad[k][s if s in ("train", "val", "test") else "train"] += 1
            if s in ("train", "val"):
                viewers.append((name, s, round(float(C[0]), 1), round(float(C[1]), 1), round(float(C[2]), 1), k))
        minq = min(quad[k]["train"] for k in "NESW")
        total_train = sum(quad[k]["train"] for k in "NESW")
        candidates.append(dict(
            cx=round(cx, 1), cy=round(cy, 1),
            bbox=[round(gx0, 1), round(gx1, 1), round(gy0, 1), round(gy1, 1)],
            n_build=len(g), buildings=[dict(cx=round(b["cx"], 1), cy=round(b["cy"], 1),
                                             area_m2=round(b["area_m2"]), h=round(b["h"], 1)) for b in g],
            quad={k: quad[k] for k in "NESW"}, min_quad_train=minq,
            total_train=total_train, total_val=sum(quad[k]["val"] for k in "NESW"),
            viewers=viewers,
        ))

    candidates.sort(key=lambda c: (-c["min_quad_train"], -c["total_val"], -c["total_train"]))
    for c in candidates[:6]:
        print(f"cand cx={c['cx']:7.1f} cy={c['cy']:7.1f} bld={c['n_build']} "
              f"minQ={c['min_quad_train']:3d} train={c['total_train']:3d} val={c['total_val']:3d} "
              f"h={[b['h'] for b in c['buildings']]}")

    if not candidates:
        raise SystemExit("no candidate region found")
    # roadmap spec: 2-3 typical buildings; prefer compact groups over chained mega-groups
    elig = [c for c in candidates if 2 <= c["n_build"] <= 4] or candidates
    L1 = elig[0]
    train_list = [v[0] for v in L1["viewers"] if v[1] == "train"]
    val_list = [v[0] for v in L1["viewers"] if v[1] == "val"]
    with open(os.path.join(OUT, "L1_fusion_train.txt"), "w") as f:
        f.write("\n".join(train_list) + "\n")
    with open(os.path.join(OUT, "L1_holdout_val.txt"), "w") as f:
        f.write("\n".join(val_list) + "\n")
    summary = dict(
        ground=round(ground, 1), cell=CELL, view_dist=VIEW_DIST,
        L1=dict(cx=L1["cx"], cy=L1["cy"], bbox=L1["bbox"],
                buildings=L1["buildings"], quad=L1["quad"],
                n_train=len(train_list), n_val=len(val_list)),
        top=[dict(cx=c["cx"], cy=c["cy"], bbox=c["bbox"], n_build=c["n_build"],
                  min_quad_train=c["min_quad_train"], total_train=c["total_train"],
                  total_val=c["total_val"], heights=[b["h"] for b in c["buildings"]])
             for c in candidates[:6]],
    )
    with open(os.path.join(OUT, "L1_region.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
        fig, ax = plt.subplots(figsize=(14, 10), dpi=140)
        zm = np.ma.masked_invalid(zmax)
        im = ax.imshow(zm, origin="lower", extent=[X0, X1, Y0, Y1], cmap="turbo",
                       vmin=ground, vmax=ground + 60)
        fig.colorbar(im, ax=ax, label="zmax (m)")
        for i, b in enumerate(blobs):
            ax.add_patch(Rectangle((b["x0"], b["y0"]), b["x1"] - b["x0"], b["y1"] - b["y0"],
                                   fill=False, ec="white", lw=0.6, alpha=0.7))
        bx = L1["bbox"]
        ax.add_patch(Rectangle((bx[0], bx[2]), bx[1] - bx[0], bx[3] - bx[2],
                               fill=False, ec="red", lw=2.0))
        ax.plot(L1["cx"], L1["cy"], "r+", ms=14)
        for name, (C, d) in poses.items():
            s = split.get(name)
            if s == "train":
                ax.plot(C[0], C[1], ".", color="#3b82f6", alpha=0.5, ms=3)
            elif s == "val":
                ax.plot(C[0], C[1], "o", color="#f59e0b", alpha=0.8, ms=4)
            elif s == "test":
                ax.plot(C[0], C[1], "x", color="#ef4444", alpha=0.6, ms=4)
        for c in candidates[1:6]:
            ax.add_patch(Rectangle((c["bbox"][0], c["bbox"][2]), c["bbox"][1] - c["bbox"][0],
                                   c["bbox"][3] - c["bbox"][2], fill=False, ec="lime", lw=1.0, alpha=0.8))
        ax.add_patch(Rectangle((tallest["x0"], tallest["y0"]), tallest["x1"] - tallest["x0"],
                               tallest["y1"] - tallest["y0"], fill=False, ec="magenta", lw=1.5))
        ax.set_title("L1 candidates (red=chosen, green=alternates, magenta=82m id18 area)")
        ax.set_xlabel("x (m, COLMAP model)"); ax.set_ylabel("y (m)")
        fig.savefig(os.path.join(OUT, "L1_topview.png"), bbox_inches="tight")
        print("saved L1_topview.png")
    except Exception as e:  # noqa: BLE001
        print("plot skipped:", e)

    print(f"CHOSEN L1: cx={L1['cx']} cy={L1['cy']} bbox={L1['bbox']} "
          f"buildings={L1['n_build']} train={len(train_list)} val={len(val_list)}")
    print("quad:", {k: L1["quad"][k] for k in "NESW"})


if __name__ == "__main__":
    main()
