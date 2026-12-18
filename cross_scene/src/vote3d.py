#!/usr/bin/env python3
"""Forward 3D semantic vote: project fused points into every image and
look up their pixel in each class mask; depth map only gates occlusion
(|point z - map depth| <= 3 m or invalid). Majority class per point.
Robust against hallucinated depths (they only veto, never attract).
Output: runs/<site>/t07_r4/vote/{labels.npz, summary.json}
"""
import json, sys
from pathlib import Path
import numpy as np
import pycolmap as p

PIPE = Path.home() / "data3/3D-Reconstruction/pipeline"
OCC_TOL = 3.0


def read_fused(p: Path):
    with open(p, "rb") as f:
        lines = []
        while True:
            ln = f.readline().decode().strip()
            lines.append(ln)
            if ln == "end_header":
                break
        nv = int([l for l in lines if l.startswith("element vertex")][0].split()[-1])
        dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                       ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
                       ("r", "u1"), ("g", "u1"), ("b", "u1")])
        a = np.frombuffer(f.read(nv * dt.itemsize), dtype=dt)
    return np.stack([a["x"], a["y"], a["z"]], 1)


def read_depth(p: Path):
    with open(p, "rb") as f:
        head = f.read(12).decode()
        w, h = (int(v) for v in head.strip("&").split("&")[:2])
        return np.frombuffer(f.read(), dtype="<f4").reshape(h, w)


def rigid(cfw):
    rot = cfw.rotation
    rot = rot() if callable(rot) else rot
    mx = rot.matrix
    mx = mx() if callable(mx) else mx
    tv = cfw.translation
    tv = tv() if callable(tv) else tv
    return np.asarray(mx, float), np.asarray(tv, float)


def main(site):
    root = PIPE / f"runs/{site}/t06_r1"
    cands = [root / "from5090", root / "dense", root]
    d6 = next(c for c in cands if (c / "sparse").exists() or (root / "dense" / "sparse").exists())
    sparse = d6 / "sparse" if (d6 / "sparse").exists() else root / "dense" / "sparse"
    depth_dir = sparse.parent / "stereo/depth_maps" if (sparse.parent / "stereo/depth_maps").exists() else d6 / "depth_maps"
    fused = d6 / "fused.ply" if (d6 / "fused.ply").exists() else root / "fused.ply"
    d7 = PIPE / f"runs/{site}/t07_r4/seg"
    rec = p.Reconstruction(str(sparse))
    xyz = read_fused(fused)
    frz = json.loads((PIPE / f"runs/{site}/freeze/freeze_v1.json").read_text())
    rect = frz.get("rect_xy_m") or frz.get("rect_xy_m_audit_frame")
    x0, x1, y0, y1 = rect
    inb = np.logical_and.reduce([xyz[:, 0] >= x0 - 5, xyz[:, 0] <= x1 + 5,
                                 xyz[:, 1] >= y0 - 5, xyz[:, 1] <= y1 + 5])
    idxs = np.nonzero(inb)[0]
    P = xyz[idxs]
    votes = np.zeros((len(P), 8), np.uint16)
    n_img = 0
    for im in rec.images.values():
        f = d7 / (Path(im.name).stem + ".npz")
        if not f.exists():
            continue
        z = np.load(f, allow_pickle=True)
        dets = json.loads(str(z["dets"]))
        if not dets:
            continue
        cam = rec.cameras[im.camera_id]
        K = np.array(cam.calibration_matrix())
        W, H = cam.width, cam.height
        R, t = rigid(im.cam_from_world())
        Xc = (R @ P.T).T + t
        zin = Xc[:, 2]
        ok = zin > 1.0
        u = np.full(len(P), -1, np.int32)
        v = np.full(len(P), -1, np.int32)
        uu = (Xc[ok, 0] / zin[ok] * K[0, 0] + K[0, 2]).astype(np.int32)
        vv = (Xc[ok, 1] / zin[ok] * K[1, 1] + K[1, 2]).astype(np.int32)
        inim = np.logical_and.reduce([uu >= 0, uu < W, vv >= 0, vv < H])
        ok_i = np.nonzero(ok)[0][inim]
        u[ok_i] = uu[inim]
        v[ok_i] = vv[inim]
        if not len(ok_i):
            continue
        dep = read_depth(depth_dir / (im.name + ".geometric.bin")) if (depth_dir / (im.name + ".geometric.bin")).exists() else None
        n_img += 1
        for det in dets:
            mm = det.get("mask")
            if not mm:
                continue
            x0b, y0b, wb, hb = mm["x"], mm["y"], mm["w"], mm["h"]
            bits = np.unpackbits(np.frombuffer(bytes.fromhex(mm["data"]), np.uint8))
            sub = bits[:wb * hb].reshape(hb, wb)
            cand = ok_i[np.logical_and.reduce([u[ok_i] >= x0b, u[ok_i] < x0b + wb,
                                               v[ok_i] >= y0b, v[ok_i] < y0b + hb])]
            if not len(cand):
                continue
            uu2, vv2 = u[cand] - x0b, v[cand] - y0b
            hit = sub[vv2, uu2].astype(bool)
            cand = cand[hit]
            if not len(cand):
                continue
            if dep is not None:
                dv = dep[v[cand], u[cand]]
                gate = np.logical_or(dv <= 0, np.abs(dv - zin[cand]) <= OCC_TOL)
                cand = cand[gate]
            if not len(cand):
                continue
            np.add.at(votes, cand[:, None], np.eye(8, dtype=np.uint16)[det["cid"]])
    best = np.argmax(votes, axis=1)
    tot = votes.sum(axis=1)
    lab = np.zeros(len(xyz), np.uint8)
    vw = np.zeros(len(xyz), np.uint8)
    lab[idxs] = np.where(tot > 0, best, 0)
    vw[idxs] = np.minimum(tot, 255)
    from collections import Counter
    cnt = Counter(lab[vw > 0].tolist())
    print(f"[{site}] images voted: {n_img}, labeled points: {int((vw > 0).sum())} "
          f"({100 * (vw > 0).mean():.1f}%)", dict(cnt.most_common()))
    out = PIPE / f"runs/{site}/t07_r4/vote"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "labels.npz", point_class=lab, point_views=vw)
    (out / "summary.json").write_text(json.dumps(
        {"site": site, "method": "forward-projection with occlusion gate",
         "images": n_img, "labeled_points": int((vw > 0).sum()),
         "class_counts": {str(k): int(v) for k, v in cnt.most_common()}},
        ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
