#!/usr/bin/env python3
"""R5-A4: source-bound distances, bands and sampling sensitivity."""
import json
import os

import numpy as np

BASE = "/home/guo/data2/worktrees/3D-Scene-Construct_r4/runs/r4/T15_geometry_diagnosis"
DEFAULT_OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "geo", "a4_metrics_bound"))
DIGESTS = os.path.join(os.path.dirname(__file__), "input_digests.json")
ROI = {"x0": -26.1, "x1": 17.2, "y0": 328.9, "y1": 349.2, "z0": -108.3, "z1": -27.4}
PAD = 2.0
X0, X1, Y0, Y1, Z0, Z1 = ROI["x0"], ROI["x1"], ROI["y0"], ROI["y1"], ROI["z0"], ROI["z1"]

CASES = {
    "fullA_mesh_vs_fullA_cloud": {
        "model_coordinate_reference": "/home/guo/data2/colmap_dense/colmap80_2048/sparse",
        "mesh": "/home/guo/data2/colmap_dense/fullA_mesh.ply",
        "cloud": os.path.join(BASE, "target_fullA_roi.ply"),
        "input_type": "fullA_mesh_cloud_pair", "roi": ROI, "pad_m": PAD,
    },
    "roofsouth25_mesh_vs_roofsouth25_cloud": {
        "model_coordinate_reference": os.path.join(BASE, "roofsouth25_2048", "sparse"),
        "mesh": os.path.join(BASE, "roofsouth25_2048", "meshed-roofsouth25.ply"),
        "cloud": os.path.join(BASE, "roofsouth25_2048", "fused.ply"),
        "input_type": "roofsouth25_geometric_cloud", "roi": ROI, "pad_m": PAD,
    },
}
HISTORICAL_POISSON = os.path.join(BASE, "target_fullA_roi_poisson.ply")


def load_ply(path):
    import open3d as o3d
    m = o3d.io.read_triangle_mesh(path, enable_post_processing=False)
    raw_v, raw_f = np.asarray(m.vertices), np.asarray(m.triangles)
    finite_v = np.isfinite(raw_v).all(axis=1)
    in_range = (raw_f >= 0).all(axis=1) & (raw_f < len(raw_v)).all(axis=1) if len(raw_f) else np.zeros(0, bool)
    valid_f = in_range.copy()
    if len(raw_f):
        safe = np.clip(raw_f, 0, max(len(raw_v)-1, 0))
        valid_f &= finite_v[safe].all(axis=1)
        valid_f &= (raw_f[:, 0] != raw_f[:, 1]) & (raw_f[:, 1] != raw_f[:, 2]) & (raw_f[:, 0] != raw_f[:, 2])
        tri = raw_v[safe]
        valid_f &= 0.5 * np.linalg.norm(np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0]), axis=1) > 1e-12
    clean_v = raw_v[finite_v]
    remap = np.full(len(raw_v), -1, dtype=np.int64); remap[finite_v] = np.arange(finite_v.sum())
    clean_f = remap[raw_f[valid_f]] if len(raw_f) else np.empty((0,3), dtype=np.int64)
    clean = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(clean_v), o3d.utility.Vector3iVector(clean_f))
    before_dup = len(clean.triangles); clean.remove_duplicated_vertices(); after_v = len(clean.vertices)
    clean.remove_duplicated_triangles(); after_dup = len(clean.triangles)
    clean.remove_degenerate_triangles(); after_deg = len(clean.triangles)
    diag = {"input_vertices": int(len(raw_v)), "input_faces": int(len(raw_f)),
            "nonfinite_vertices_removed": int((~finite_v).sum()),
            "invalid_or_degenerate_faces_removed": int(len(raw_f)-valid_f.sum()),
            "duplicate_faces_removed": int(before_dup-after_dup),
            "degenerate_faces_removed": int(after_dup-after_deg),
            "vertices_after_duplicate_cleanup": int(after_v),
            "faces_after_cleanup": int(after_deg), "diagnostic_only": bool((~finite_v).any() or (~valid_f).any())}
    return np.asarray(clean.vertices), np.asarray(clean.triangles), diag


def faces_in_pad(V, F):
    C = V[F].mean(1)
    sel = ((C[:, 0] >= X0 - PAD) & (C[:, 0] <= X1 + PAD) &
           (C[:, 1] >= Y0 - PAD) & (C[:, 1] <= Y1 + PAD) &
           (C[:, 2] >= Z0 - PAD) & (C[:, 2] <= Z1 + PAD))
    return F[sel], C[sel]


def points_in_pad(path):
    import open3d as o3d
    P = np.asarray(o3d.io.read_point_cloud(path).points)
    sel = ((P[:, 0] >= X0 - PAD) & (P[:, 0] <= X1 + PAD) &
           (P[:, 1] >= Y0 - PAD) & (P[:, 1] <= Y1 + PAD) &
           (P[:, 2] >= Z0 - PAD) & (P[:, 2] <= Z1 + PAD))
    return P[sel]


def kd(P):
    import open3d as o3d
    return o3d.geometry.KDTreeFlann(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)))


def dist(k, Q):
    out = np.empty(len(Q))
    for i, q in enumerate(Q):
        _, _, d2 = k.search_knn_vector_3d(q, 1); out[i] = np.sqrt(d2[0])
    return out


def sample_area(V, F, n=100000, seed=851):
    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    a = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(F), size=n, p=a / a.sum())
    r1 = np.sqrt(rng.random(n)); r2 = rng.random(n)
    P = (1 - r1)[:, None] * v0[idx] + (r1 * (1 - r2))[:, None] * v1[idx] + (r1 * r2)[:, None] * v2[idx]
    return P


def file_sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def validate_case(case_name, case, manifest):
    required = {"model_coordinate_reference", "mesh", "cloud", "input_type", "roi", "pad_m"}
    if set(case) != required:
        raise ValueError(f"{case_name}: case binding fields mismatch")
    if case["input_type"] not in {"fullA_mesh_cloud_pair", "roofsouth25_geometric_cloud"}:
        raise ValueError(f"{case_name}: unsupported input_type")
    if "target50" in case["cloud"].lower():
        raise ValueError(f"{case_name}: target50 cloud cannot be paired with this mesh")
    if case["roi"] != ROI or float(case["pad_m"]) != PAD:
        raise ValueError(f"{case_name}: ROI/pad mismatch")
    assets = manifest.get(case_name)
    if not isinstance(assets, dict):
        raise ValueError(f"{case_name}: digest binding missing")
    for field in ("model_coordinate_reference", "mesh", "cloud", "input_type", "roi", "pad_m"):
        if assets.get(field) != case[field]:
            raise ValueError(f"{case_name}: {field} binding mismatch")
    if not os.path.isdir(case["model_coordinate_reference"]):
        raise FileNotFoundError(f"{case_name}: model missing: {case['model_coordinate_reference']}")
    for role in ("mesh", "cloud"):
        path = case[role]
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{case_name}: {role} missing: {path}")
        expected = assets.get("sha256", {}).get(role)
        if not expected or file_sha256(path) != expected:
            raise ValueError(f"{case_name}: {role} digest mismatch")
    model_parts = assets.get("sha256", {}).get("model")
    if not isinstance(model_parts, dict) or set(model_parts) != {"images.bin", "cameras.bin", "points3D.bin"}:
        raise ValueError(f"{case_name}: model digest binding missing")
    for rel, expected in model_parts.items():
        if file_sha256(os.path.join(case["model_coordinate_reference"], rel)) != expected:
            raise ValueError(f"{case_name}: model digest mismatch: {rel}")


def horizontal_candidates(V, Fc, Cc):
    """Height bands only. Neighbouring structures can contribute to the top band."""
    cr = np.cross(V[Fc[:, 1]] - V[Fc[:, 0]], V[Fc[:, 2]] - V[Fc[:, 0]])
    area = 0.5 * np.linalg.norm(cr, axis=1)
    ln = np.linalg.norm(cr, axis=1); ln[ln == 0] = 1
    nz = np.abs(cr[:, 2] / ln); horiz = nz > 0.7
    bands = {
        "near_ground_z_le_-100": (Cc[:, 2] <= -100) & horiz,
        "middle_-100_to_-32": (Cc[:, 2] > -100) & (Cc[:, 2] <= -32) & horiz,
        "top_z_gt_-32": (Cc[:, 2] > -32) & horiz,
    }
    return area, horiz, bands


def main():
    import open3d as o3d
    out = os.environ.get("A4_OUT", DEFAULT_OUT)
    if os.path.exists(out):
        raise FileExistsError(f"refusing to overwrite existing A4 output: {out}")
    with open(DIGESTS, encoding="utf-8") as f:
        manifest = json.load(f)
    for name, case in CASES.items():
        validate_case(name, case, manifest)
    if file_sha256(HISTORICAL_POISSON) != manifest["historical"]["target_fullA_roi_poisson.ply"]:
        raise ValueError("historical mesh digest mismatch")
    os.makedirs(out)
    rec = {"diagnostic_only": True, "binding_sha256": file_sha256(DIGESTS), "schema": "r5_a4_metrics_v1", "roi": ROI, "pad_m": PAD, "cases": {}}
    case = CASES["fullA_mesh_vs_fullA_cloud"]
    V, F, mesh_diag = load_ply(case["mesh"]); Fc, Cc = faces_in_pad(V, F)
    P = points_in_pad(case["cloud"]); k = kd(P)
    d = dist(k, Cc)
    rec["cases"]["fullA_mesh_vs_fullA_cloud"] = {
        "model_coordinate_reference": case["model_coordinate_reference"], "mesh": case["mesh"], "cloud": case["cloud"],
        "input_type": case["input_type"], "roi": ROI, "pad_m": PAD,
        "mesh_diagnostics": mesh_diag, "mesh_faces": int(len(Fc)), "cloud_points": int(len(P)),
        "p50_p90_max_m": [round(float(np.percentile(d, q)), 3) for q in (50, 90, 100)],
        "faces_gt_2m": int((d > 2).sum())}
    case = CASES["roofsouth25_mesh_vs_roofsouth25_cloud"]
    V, F, mesh_diag = load_ply(case["mesh"]); Fc, Cc = faces_in_pad(V, F)
    area, horiz, bands = horizontal_candidates(V, Fc, Cc)
    rec["cases"]["roofsouth25_mesh_vs_roofsouth25_cloud"] = {
        "model_coordinate_reference": case["model_coordinate_reference"], "mesh": case["mesh"], "cloud": case["cloud"], "input_type": case["input_type"], "roi": ROI, "pad_m": PAD,
        "mesh_diagnostics": mesh_diag,
        "bands": {k: {"faces": int(v.sum()), "area_m2": round(float(area[v].sum()), 2)} for k, v in bands.items()},
        "horizontal_total_area_m2": round(float(area[horiz].sum()), 2)}
    P2 = points_in_pad(case["cloud"]); k2 = kd(P2)
    dface = dist(k2, Cc); S = sample_area(V, Fc, 100000, 851); ds = dist(k2, S)
    rec["cases"]["roofsouth25_mesh_vs_roofsouth25_cloud"]["distances"] = {
        "cloud_points": int(len(P2)),
        "face_uniform_p50_p90_max_m": [round(float(np.percentile(dface, q)), 3) for q in (50, 90, 100)],
        "area_uniform_p50_p90_max_m": [round(float(np.percentile(ds, q)), 3) for q in (50, 90, 100)],
        "area_sample_n": 100000, "seed": 851, "direction": "mesh->cloud"}
    # Historical Poisson summary is explicitly diagnostic; retain invalid-face counts before filtering.
    Vp, Fp, pdiag = load_ply(HISTORICAL_POISSON)
    m2 = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(Vp), o3d.utility.Vector3iVector(Fp))
    _, counts, _ = m2.cluster_connected_triangles(); counts = np.asarray(counts)
    rec["historical_fullA_poisson_diagnostic"] = {"mesh": HISTORICAL_POISSON, "input_type": "historical_fullA_poisson_mesh", "diagnostic_only": True,
        "mesh_diagnostics": pdiag, "components": int((counts > 0).sum()), "main_faces": int(counts.max()),
        "total_faces": int(len(Fp)), "main_fraction": round(float(counts.max() / len(Fp)), 4)}
    with open(os.path.join(out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(rec, ensure_ascii=False, indent=1, allow_nan=False))


if __name__ == "__main__":
    main()
