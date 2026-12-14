#!/usr/bin/env python3
"""L0-C readback: overlays and a per-face ledger for the real target50 sample."""
import csv
import hashlib
import json
import os
import sys

import cv2
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "pipeline"))
import gate3_vote as v  # noqa: E402
import mesh_io  # noqa: E402
import vote_ops  # noqa: E402
from common import ClassTable, load_vocab  # noqa: E402

RUN = os.environ.get("READBACK_RUN", os.path.join(REPO, "runs", "20261214_r3"))
MESH_MANIFEST = os.path.join(RUN, "l0c_input", "l0c_mesh_manifest.json")
ATTR = os.path.join(RUN, "l0c_target_vote", "A_04_mesh_attributes.npz")
SEG = os.path.join(RUN, "l0c_target_seg", "A")
FRAMES = os.path.join(REPO, "reports", "audit_20261214_r2", "frozen",
                      "l0c_target50_frames.csv")
POSES = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem/gate3/poses_local.json"
PHOTO = "/home/guo/data3/dji_data/溧水/倾斜摄影/小区"
OUT = os.path.join(RUN, "l0c_readback")
D0 = 80.0


def project(K, D, point):
    mat = np.array([[K[0], 0, K[2]], [0, K[1], K[3]], [0, 0, 1]])
    return cv2.projectPoints(point.reshape(1, 3), np.zeros(3), np.zeros(3), mat, D)[0][0, 0]


def main():
    os.makedirs(OUT, exist_ok=True)
    table = ClassTable(load_vocab(os.path.join(REPO, "configs", "scene_vocab_macro7.json")))
    pal = table.palette()
    manifest = json.load(open(MESH_MANIFEST))
    entry = manifest["meshes"]["A"]
    mesh = mesh_io.load_mesh(entry["path"], allow_degenerate=False)
    V0 = np.asarray(mesh["vertices"], np.float64)
    F = np.asarray(mesh["faces"], np.int64)
    M = np.asarray(entry["transform"]["matrix"], np.float64)
    V = (np.c_[V0, np.ones(len(V0))] @ M.T)[:, :3]
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    fn = fn / np.linalg.norm(fn, axis=1, keepdims=True)
    z = np.load(ATTR)
    if hashlib.sha1(F.astype(np.int32).tobytes()).hexdigest() != z["face_order_sha1"].item():
        raise ValueError("mesh face order mismatch")
    if len(F) != len(z["label_id"]):
        raise ValueError("mesh/attributes face count mismatch")
    lab = z["label_id"]; ev = z["evidence_type"]; wbest = z["weight_best"]
    poses = json.load(open(POSES))["A"]
    rows = list(csv.DictReader(open(FRAMES)))
    by_gi = {int(v["global_index"]): (n, v) for n, v in poses["frames"].items()}
    scene = None
    import open3d as o3d
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh(
        o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32))))

    target = np.array([-25.8, 366.2, -71.2])
    target_l = M[:3, :3] @ target + M[:3, 3]
    C = V[F].mean(1)
    d = np.linalg.norm(C - target_l, axis=1)
    picks = {
        "observed": int(np.argmin(np.where((ev == 1), d, 1e9))),
        "unobserved": int(np.argmin(np.where((ev == 0), d, 1e9))),
    }
    ledger = {}
    for tag, fi in picks.items():
        rec = {"face": int(fi), "label": table.id2label.get(int(lab[fi]), "unknown"),
               "evidence": int(ev[fi]), "weight_best": float(wbest[fi]),
               "centroid_local": [round(float(x), 3) for x in C[fi]],
               "distance_to_target_m": round(float(d[fi]), 3), "frames": []}
        for row in rows:
            gi = int(row["global_index"])
            name, e = by_gi[gi]
            Rc = np.asarray(e["R_wc"], float); Cc = np.asarray(e["C"], float)
            K, D, whc = v.camera_of(e, poses)
            zc = Rc @ (C[fi] - Cc)
            if zc[2] <= 1e-6:
                rec["frames"].append({"frame": gi, "status": "behind"})
                continue
            u, vv = project(K, D, zc)
            seg = np.load(os.path.join(SEG, f"seg_{gi}.npz"))
            lm = seg["label_map"]; cf = seg["conf_map"]
            sc = lm.shape[::-1] / np.asarray(whc)
            uu, vp = map(int, np.floor([u, vv] * sc))
            inside = 0 <= uu < lm.shape[1] and 0 <= vp < lm.shape[0]
            pix_lab = int(lm[vp, uu]) if inside else -1
            hit = {"frame": gi, "uv_full": [round(float(u), 1), round(float(vv), 1)],
                   "seg_pixel": [uu, vp], "seg_label": table.id2label.get(pix_lab, "unknown") if pix_lab >= 0 else None,
                   "seg_conf": round(float(cf[vp, uu]), 4) if inside else None}
            # Independent ray from the camera through the centroid.
            dirs = v.ray_dirs(K, D, lm.shape[1], lm.shape[0], sc)
            d_cam = dirs[vp, uu] if inside else None
            if d_cam is not None:
                dw = v.camera_dirs_to_world(d_cam, Rc)
                dw = dw / np.linalg.norm(dw)
                ans = scene.cast_rays(o3d.core.Tensor(
                    np.concatenate([Cc, dw]).astype(np.float32)[None, :]))
                t = float(ans["t_hit"].numpy()[0])
                prim = int(ans["primitive_ids"].numpy()[0])
                hit["ray_t"] = round(t, 3) if np.isfinite(t) else None
                hit["ray_face"] = prim if np.isfinite(t) else None
                hit["ray_face_matches"] = bool(np.isfinite(t) and prim == fi)
                if np.isfinite(t):
                    cosv = abs(float(np.dot(fn[fi], dw)))
                    hit["weight_if_voted"] = round(float(hit["seg_conf"] or 0) * cosv /
                                                   (1 + (t / D0) ** 2), 6)
            rec["frames"].append(hit)
        ledger[tag] = rec

    # Overlay for the frame with the most valid pixels.
    best = None
    for row in rows:
        gi = int(row["global_index"])
        lm = np.load(os.path.join(SEG, f"seg_{gi}.npz"))["label_map"]
        if best is None or int((lm > 0).sum()) > best[0]:
            best = (int((lm > 0).sum()), gi)
    gi = best[1]
    name, e = by_gi[gi]
    Rc = np.asarray(e["R_wc"], float); Cc = np.asarray(e["C"], float)
    K, D, whc = v.camera_of(e, poses)
    lm = np.load(os.path.join(SEG, f"seg_{gi}.npz"))["label_map"]
    H, W = lm.shape
    sc = np.array([W, H]) / whc
    dirs = v.ray_dirs(K, D, W, H, sc).reshape(-1, 3)
    dirs = v.camera_dirs_to_world(dirs, Rc)
    dirs = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
    rays = np.concatenate([np.tile(Cc, (H * W, 1)), dirs], axis=1).astype(np.float32)
    ans = scene.cast_rays(o3d.core.Tensor(rays))
    prim = ans["primitive_ids"].numpy().astype(int)
    hit = np.isfinite(ans["t_hit"].numpy())
    face_lab = np.where(hit, lab[np.clip(prim, 0, len(lab) - 1)], 0)
    overlay = face_lab.reshape(H, W)
    flight = next(r["flight"] for r in rows if int(r["global_index"]) == gi)
    src = cv2.imread(os.path.join(PHOTO, flight, name))
    src_s = cv2.resize(src, (W, H), interpolation=cv2.INTER_AREA)
    out = src_s.copy()
    m = overlay > 0
    out[m] = (0.5 * pal[overlay[m]][:, ::-1].astype(np.float32) +
              0.5 * out[m].astype(np.float32)).astype(np.uint8)
    tl = M[:3, :3] @ target + M[:3, 3]
    zc = Rc @ (tl - Cc)
    uv = project(K, D, zc)
    if zc[2] > 0 and np.all((uv >= 0) & (uv < whc)):
        u, vv = map(int, uv * sc)
        cv2.drawMarker(out, (u, vv), (0, 0, 255), cv2.MARKER_CROSS, 30, 2)
        half = 260
        x0 = max(0, u - half); x1 = min(W, u + half)
        y0 = max(0, vv - half); y1 = min(H, vv + half)
        cv2.imwrite(os.path.join(OUT, f"target_crop_{gi}.jpg"), out[y0:y1, x0:x1],
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
        cx, cy = map(int, uv)
        cv2.drawMarker(src, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 60, 5)
        cv2.imwrite(os.path.join(OUT, f"source_crop_{gi}.jpg"),
                    src[max(0, cy - 900):cy + 900, max(0, cx - 900):cx + 900],
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
    cv2.imwrite(os.path.join(OUT, f"overlay_{gi}.jpg"), out,
                [cv2.IMWRITE_JPEG_QUALITY, 88])
    summary = {"frame": gi, "image": name, "target_local": [round(float(x), 2) for x in tl],
               "valid_pixels": best[0], "ledger": ledger,
               "overlay": os.path.join(OUT, f"overlay_{gi}.jpg")}
    json.dump(summary, open(os.path.join(OUT, "readback.json"), "w"),
              ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2)[:6000])


if __name__ == "__main__":
    main()
