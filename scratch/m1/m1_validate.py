#!/usr/bin/env python3
"""M1 acceptance validation for the L1 geometric mesh (lab side).

Steps: strict load_mesh (explicit face-exclusion candidate only if the raw
Poisson mesh fails), mesh stats, Open3D renders (top + 2 obliques), and
holdout-view overlays (mesh vertices projected into original val photos with
full COLMAP distortion via the audited colmap_io path).
"""
import csv
import json
import os
import sys

import numpy as np

REPO = "/home/guo/data2/worktrees/3D-Scene-Construct_r4"
sys.path.insert(0, os.path.join(REPO, "pipeline"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import colmap_io   # noqa: E402
import mesh_io     # noqa: E402
import mesh_repair  # noqa: E402  (build_candidate/stats/write_ply from R5-A)

M1 = "/home/guo/data2/colmap_dense/m1"
MODEL = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/sfm_branch/gate1/outA_prior/0"
A_IMAGES = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/sfm_branch/gate1/A_images"
OUT = os.path.join(M1, "validate")
L1 = json.load(open(os.path.join(M1, "L1_region.json"), encoding="utf-8"))["L1"]
CX, CY = L1["cx"], L1["cy"]


def load_or_repair(mesh_path):
    """Strict load_mesh; if it fails, build explicit face-exclusion candidate."""
    rec = {"mesh": mesh_path, "raw_load_mesh": None, "repair": None}
    try:
        m = mesh_io.load_mesh(mesh_path)
        rec["raw_load_mesh"] = "PASS"
        return m, rec
    except Exception as e:  # noqa: BLE001
        rec["raw_load_mesh"] = f"FAIL: {e}"
    V, F, _, _ = mesh_repair.read(mesh_path)
    badv, exclude, deg, source_faces, used, Fn = mesh_repair.build_candidate(V, F)
    Vk = V[used]
    out = mesh_path.replace(".ply", "_face_exclusion_candidate.ply")
    mesh_repair.write_ply(out, Vk, Fn)
    mesh_io.load_mesh(out)  # must pass
    rec["repair"] = {
        "candidate": out,
        "bad_vertices": int(len(badv)),
        "excluded_faces": int(len(exclude)),
        "degenerate_faces": int(len(deg)),
        "faces_before": int(len(F)), "faces_after": int(len(Fn)),
        "vertices_before": int(len(V)), "vertices_after": int(len(Vk)),
    }
    return mesh_io.load_mesh(out), rec


def render_views(mesh, out_dir, tag):
    import open3d as o3d
    V = np.asarray(mesh["vertices"], np.float64)
    F = np.asarray(mesh["faces"], np.int64)
    o3m = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F.astype(np.int32)))
    o3m.compute_vertex_normals()
    cen = V.mean(axis=0)
    ext = V.max(axis=0) - V.min(axis=0)
    r = max(ext[0], ext[1])

    def render(eye, up, name):
        rr = o3d.visualization.rendering.OffscreenRenderer(1920, 1440)
        rr.scene.set_background([1, 1, 1, 1])
        mat = o3d.visualization.rendering.MaterialRecord()
        mat.shader = "defaultLit"
        rr.scene.add_geometry("m", o3m, mat)
        rr.setup_camera(50.0, cen, np.asarray(eye, float), np.asarray(up, float))
        o3d.io.write_image(os.path.join(out_dir, name), rr.render_to_image())

    top_eye = [CX, CY, cen[2] + r * 1.35]
    render(top_eye, [0, 1, 0], f"{tag}_top.png")
    render([CX + r * 0.9, CY - r * 0.9, cen[2] + r * 0.7], [0, 0, 1], f"{tag}_oblique_SE.png")
    render([CX - r * 0.9, CY + r * 0.9, cen[2] + r * 0.7], [0, 0, 1], f"{tag}_oblique_NW.png")


def overlay_views(mesh, model, names, out_dir):
    """Project mesh vertices into original photos (full distortion), dot overlay."""
    from PIL import Image, ImageFilter
    V = np.asarray(mesh["vertices"], np.float64)
    for name in names:
        uv, depth = model.project(name, V)
        u, v = uv[:, 0], uv[:, 1]
        src = os.path.join(A_IMAGES, name)
        im = Image.open(src)
        W0, H0 = im.size
        im = im.convert("RGB")
        im.thumbnail((2048, 2048))
        Wt, Ht = im.size
        sx, sy = Wt / W0, Ht / H0
        ui = (u * sx).astype(np.int64)
        vi = (v * sy).astype(np.int64)
        keep = (ui >= 0) & (ui < Wt) & (vi >= 0) & (vi < Ht) & (depth > 0.5)
        ui, vi = ui[keep], vi[keep]
        if len(ui) > 60000:
            sel = np.random.default_rng(7).choice(len(ui), 60000, replace=False)
            ui, vi = ui[sel], vi[sel]
        arr = np.asarray(im)
        layer = arr.copy()
        layer[vi, ui, 0] = 255
        layer[vi, ui, 1] = 30
        layer[vi, ui, 2] = 30
        out = Image.fromarray(layer).filter(ImageFilter.MaxFilter(3))
        out.save(os.path.join(out_dir, f"overlay_{name.rsplit('.', 1)[0]}.jpg"), quality=88)
        print(f"overlay {name}: {int(keep.sum())} verts in frustum")


def main():
    os.makedirs(OUT, exist_ok=True)
    meshes = {
        "d10t10": os.path.join(M1, "meshed-poisson-d10t10.ply"),
        "d9t10": os.path.join(M1, "meshed-poisson-d9t10.ply"),
    }
    report = {"L1": L1, "meshes": {}}
    loaded = {}
    for tag, path in meshes.items():
        if not os.path.exists(path):
            report["meshes"][tag] = {"error": "missing"}
            continue
        m, rec = load_or_repair(path)
        V = np.asarray(m["vertices"], np.float64)
        F = np.asarray(m["faces"], np.int64)
        st = mesh_repair.stats(V, F)
        rec.update({"vertices": int(len(V)), "faces": int(len(F)),
                    "bbox": [np.round(V.min(axis=0), 1).tolist(), np.round(V.max(axis=0), 1).tolist()],
                    "stats": {k: (v if not isinstance(v, dict) else v) for k, v in st.items()}})
        report["meshes"][tag] = rec
        loaded[tag] = m
        print(tag, json.dumps({k: rec[k] for k in ("raw_load_mesh", "vertices", "faces") if k in rec}))

    primary = "d10t10" if "d10t10" in loaded else ("d9t10" if "d9t10" in loaded else None)
    if primary is None:
        raise SystemExit("no mesh available")
    m = loaded[primary]
    print("rendering views for", primary)
    render_views(m, OUT, primary)

    model = colmap_io.read_model(MODEL)
    holdout = [l.strip() for l in open(os.path.join(M1, "L1_holdout_val.txt")) if l.strip()]
    byq = {"N": [], "S": [], "W": [], "E": []}
    for name in holdout:
        im = model.by_name.get(name)
        if im is None:
            continue
        R = colmap_io.qvec2rotmat(im["qvec"])
        C = -(R.T @ im["tvec"])
        az = np.degrees(np.arctan2(C[0] - CX, C[1] - CY)) % 360.0
        q = "NESW"[int(((az + 45.0) % 360.0) // 90.0) % 4]
        byq[q].append((name, float(np.hypot(C[0] - CX, C[1] - CY))))
    pick = []
    for q in ("N", "S", "W"):
        byq[q].sort(key=lambda x: x[1])
        pick += [n for n, _ in byq[q][:2]]
    report["holdout_overlays"] = pick
    print("holdout picks:", pick)
    overlay_views(m, model, pick, OUT)

    with open(os.path.join(OUT, "M1_result.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print("M1_result.json written")


if __name__ == "__main__":
    main()
