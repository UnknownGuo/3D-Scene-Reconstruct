#!/usr/bin/env python3
"""Gate3 Step 5 — independent object instances from frozen vote attributes.

Consumes ``{VOTE_OUT}/{tag}_04_mesh_attributes.npz`` plus the same mesh
manifest the voter used (strict digest / frame binding; sources are never
rewritten).  Buildings are partitioned by *roof-core seeded graph BFS*: planar
roof faces (|nz| > ROOF_ABS_NZ, above CORE_MIN_TOP_RELM local ground) form
cores, and every building-labelled face is claimed by the nearest core in
face-adjacency graph distance — so two bodies bridged by a mislabeled canopy
sliver split at the graph midpoint instead of merging.  Vehicles are
connected components over vehicle-labelled faces with size gates.

Every body then passes acceptance gates (footprint area, roof fraction, height
span, at least one observed face); rejects are recorded with reasons and keep
instance id 0.  Deterministic: ties resolve by lowest core id then lowest
face index.

Env: VOTE_OUT, INST_OUT, MESH_MANIFEST, FRAMES_CSV, GATE_DIR, REGIONS (A),
     VOTE_VOCAB / VOTE_VOCAB_PROFILE as in gate3_vote.
Outputs (per region tag):
  {INST_OUT}/{tag}_05_instances.npz            per-face instance ids + binding
  {INST_OUT}/{tag}_building_index.csv         one row per instance / reject
  {INST_OUT}/{tag}_05_instances_overview.png   top view, one colour per building
  {INST_OUT}/instances/{tag}_b{id}/           mesh.ply, source_faces.csv,
                                              best_view.jpg, stats.json
  {INST_OUT}/run_meta.json
"""
import csv
import hashlib
import json
import os
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (ClassTable, load_config, load_vocab,  # noqa: E402
                    memory_rss_mb, vocab_digest, write_run_meta)
import mesh_io     # noqa: E402
import vote_ops    # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = load_config()
PROJECT = CFG["project"]
VCFG = CFG["gate3"]["vote"]
OUT = os.environ.get("INST_OUT") or os.path.join(PROJECT["stage1_sem"], "instances")
VOTE = os.environ.get("VOTE_OUT") or VCFG.get("vote_out") or CFG["paths"]["pilot_vote"]
SEG = os.environ.get("SEG_OUT", "")  # only used for provenance notes
GATE = os.environ.get("GATE_DIR", PROJECT["stage1_sem"])
FRAMES_CSV = os.environ.get("FRAMES_CSV") or VCFG.get("frames_selected")
if FRAMES_CSV and not os.path.isabs(FRAMES_CSV):
    FRAMES_CSV = os.path.join(REPO, FRAMES_CSV)
MESH_MANIFEST = os.environ.get("MESH_MANIFEST") or VCFG.get("mesh_manifest")
if MESH_MANIFEST and not os.path.isabs(MESH_MANIFEST):
    MESH_MANIFEST = os.path.join(REPO, MESH_MANIFEST)
VOCAB_PROFILE = os.environ.get("VOTE_VOCAB_PROFILE") or VCFG.get("vocab_profile", "macro7")
if VOCAB_PROFILE != "macro7":
    raise ValueError("building_instances only supports the macro7 profile")
VOCAB_PATH = os.environ.get("VOTE_VOCAB") or VCFG.get("vocab") or os.path.join(
    REPO, "configs", "scene_vocab_macro7.json")
if not os.path.isabs(VOCAB_PATH):
    VOCAB_PATH = os.path.join(REPO, VOCAB_PATH)
REGIONS = [r for r in os.environ.get("REGIONS", "A").split(",") if r]

GATES = CFG["m3"]["building"]
ROOF_ABS_NZ = GATES["roof_abs_nz"]
CORE_CELL = GATES["core_cell_m"]
CORE_MERGE_DIST_M = GATES["core_merge_m"]
CORE_MIN_M2 = GATES["core_min_area_m2"]
CORE_MIN_TOP_RELM = GATES["core_min_clearance_m"]
MIN_BUILD_AREA_M2 = GATES["min_area_m2"]
MIN_ROOF_FRACTION = GATES["min_roof_fraction"]
MIN_WALL_FRACTION = GATES["min_wall_fraction"]
MIN_HEIGHT_SPAN_M = GATES["min_height_span_m"]
MIN_OBSERVED_FACES = GATES["min_observed_faces"]
VEH_MIN_AREA_M2 = GATES["vehicle_min_area_m2"]
VEH_MAX_AREA_M2 = GATES["vehicle_max_area_m2"]
VEH_MAX_SPAN_M = GATES["vehicle_max_span_m"]
GROUND_CELL = GATES["ground_cell_m"]
GROUND_RADIUS = GATES["ground_radius_m"]
GROUND_PCT = GATES["ground_percentile"]


def _apply_transform(V, spec):
    """Same contract as gate3_vote._apply_transform (strict rigid matrix4)."""
    if not spec:
        raise ValueError("manifest transform must be stated explicitly")
    if spec.get("type") == "identity":
        return V.astype(np.float32), np.eye(4)
    if spec.get("type") != "matrix4":
        raise ValueError(f"unsupported mesh transform type: {spec.get('type')}")
    M = np.asarray(spec["matrix"], np.float64).reshape(4, 4)
    R = M[:3, :3]
    if (not np.isfinite(M).all() or not np.allclose(M[3], [0, 0, 0, 1])
            or not np.allclose(R.T @ R, np.eye(3)) or np.linalg.det(R) <= 0):
        raise ValueError("expected a finite rigid mesh transform")
    Vh = np.concatenate([V.astype(np.float64), np.ones((len(V), 1))], axis=1)
    return (Vh @ M.T)[:, :3].astype(np.float32), M


def load_mesh_entry(manifest_path, tag):
    """Strict manifest load: required keys, digest, units m, up z."""
    manifest = json.load(open(manifest_path, encoding="utf-8"))
    entry = manifest["meshes"][tag]
    for key in ("path", "digest", "coordinate_frame", "units", "up_axis", "transform"):
        if not entry.get(key):
            raise ValueError(f"mesh manifest {tag}: missing/empty {key}")
    if entry["units"] != "m" or entry["up_axis"] != "z":
        raise ValueError("mesh units and up_axis must be m and z")
    mesh = mesh_io.load_mesh(entry["path"])
    if mesh_io.mesh_digest(mesh) != entry["digest"]:
        raise ValueError(f"mesh digest mismatch for {tag}")
    V = np.asarray(mesh["vertices"], np.float64)
    F = np.asarray(mesh["faces"], np.int64)
    V, M = _apply_transform(V, entry["transform"])
    return V, F, entry, M


def load_attributes(npz_path, F):
    z = np.load(npz_path)
    if int(z["face_count"][0]) != len(F):
        raise ValueError(f"face_count mismatch: npz={int(z['face_count'][0])} mesh={len(F)}")
    sha32 = hashlib.sha1(F.astype("<i4").tobytes()).hexdigest()
    sha64 = hashlib.sha1(F.astype("<i8").tobytes()).hexdigest()
    if str(z["face_order_sha1"][0]) not in (sha32, sha64):
        raise ValueError("face order sha1 mismatch: attributes were built for another mesh")
    return z


def _blob_grid(xy, mask, cell):
    """Union-find blobs on a cell grid; returns per-point blob id (>=1) or 0."""
    x0, y0 = xy[:, 0].min(), xy[:, 1].min()
    nx = int(np.ceil((xy[:, 0].max() - x0) / cell)) + 1
    ny = int(np.ceil((xy[:, 1].max() - y0) / cell)) + 1
    ix = np.clip(((xy[:, 0] - x0) / cell).astype(np.int64), 0, nx - 1)
    iy = np.clip(((xy[:, 1] - y0) / cell).astype(np.int64), 0, ny - 1)
    gid = iy * nx + ix
    parent = {}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    by_cell = {}
    for i, g in enumerate(gid):
        if not mask[i]:
            continue
        by_cell.setdefault(int(g), []).append(i)
    for g in by_cell:
        parent.setdefault(g, g)
    # 4-connectivity over cells
    for g, members in by_cell.items():
        for d in (1, nx):
            for gg in (g - d, g + d):
                if (gg in by_cell and
                        abs(g % nx - gg % nx) + abs(g // nx - gg // nx) == 1):
                    ra, rb = find(g), find(gg)
                    if ra != rb:
                        parent[max(ra, rb)] = min(ra, rb)
    cores = {}
    for g, members in sorted(by_cell.items()):
        r = find(g)
        cores.setdefault(r, []).extend(members)
    return cores  # root -> face indices


def roof_cores(fc, nz, zrel, mask_building, area, cell=CORE_CELL,
               min_m2=CORE_MIN_M2, min_top=CORE_MIN_TOP_RELM):
    """Planar roof-core faces: building faces with |nz|>ROOF_ABS_NZ, gridded
    into blobs; a blob qualifies by its summed face area and top height."""
    roof = mask_building & (nz > ROOF_ABS_NZ)
    idx = np.flatnonzero(roof)
    if len(idx) == 0:
        return []
    cores = []
    for root, members in _blob_grid(fc[idx], np.ones(len(idx), bool), cell).items():
        m = idx[np.asarray(members, np.int64)]
        if float(area[m].sum()) < min_m2:
            continue
        if float(zrel[m].max()) < min_top:
            continue
        cores.append(np.sort(m))
    # merge cores whose centroids sit within CORE_MERGE_DIST_M: one building
    # can yield several roof planes (L-shapes, split blobs); separate freestanding
    # buildings are farther apart than this.
    if len(cores) > 1:
        cen = np.asarray([fc[c].mean(axis=0) for c in cores])
        uf = list(range(len(cores)))

        def find(a):
            while uf[a] != a:
                uf[a] = uf[uf[a]]
                a = uf[a]
            return a

        for i in range(len(cores)):
            for j in range(i + 1, len(cores)):
                if float(np.linalg.norm(cen[i] - cen[j])) < CORE_MERGE_DIST_M:
                    ra, rb = find(i), find(j)
                    if ra != rb:
                        uf[max(ra, rb)] = min(ra, rb)
        merged = {}
        for i, c in enumerate(cores):
            merged.setdefault(find(i), []).append(c)
        cores = [np.sort(np.concatenate(v)) for v in merged.values()]
    cores.sort(key=lambda c: (float(fc[c, 0].min()), float(fc[c, 1].min()), int(c[0])))
    return cores


def partition_by_cores(adj_pairs, mask, cores):
    """Multi-source BFS over ``mask`` faces seeded by ``cores``; returns
    assignment (0 = unclaimed) and the core id each claim came from."""
    claim = np.zeros(len(mask), np.int64)
    core_of = np.zeros(len(mask), np.int64)
    src = np.concatenate([np.stack([c, np.full(len(c), i + 1)], 1)
                          for i, c in enumerate(cores)]) \
        if cores else np.zeros((0, 2), np.int64)
    for f, cid in src:
        claim[f] = cid
        core_of[f] = cid
    # build restricted adjacency once
    idx_in = np.flatnonzero(mask)
    in_set = np.zeros(len(mask), bool)
    in_set[idx_in] = True
    both = in_set[adj_pairs[:, 0]] & in_set[adj_pairs[:, 1]]
    radj = adj_pairs[both]
    nbr = {}
    for a, b in radj:
        nbr.setdefault(int(a), []).append(int(b))
        nbr.setdefault(int(b), []).append(int(a))
    frontier = [int(f) for f in src[:, 0]]
    while frontier:
        nxt = []
        for f in frontier:
            cid = claim[f]
            for w in sorted(nbr.get(f, ())):
                if claim[w] == 0:
                    claim[w] = cid
                    core_of[w] = cid
                    nxt.append(w)
        # deterministic ordering: process next layer in face-index order
        frontier = sorted(set(nxt))
    return claim, core_of


def gate_body(nz, zrel, area, faces, evi):
    """Acceptance gates for one candidate building body. Returns (ok, reason,
    stats)."""
    a = float(area[faces].sum())
    if a < MIN_BUILD_AREA_M2:
        return False, f"area<{MIN_BUILD_AREA_M2}", {"area_m2": round(a, 1)}
    roof = float(area[faces][nz[faces] > ROOF_ABS_NZ].sum())
    if roof / a < MIN_ROOF_FRACTION:
        return False, f"roof_fraction<{MIN_ROOF_FRACTION}", {
            "area_m2": round(a, 1), "roof_fraction": round(roof / a, 3)}
    wall = float(area[faces][nz[faces] <= ROOF_ABS_NZ].sum())
    if wall / a < MIN_WALL_FRACTION:
        return False, f"wall_fraction<{MIN_WALL_FRACTION}", {
            "area_m2": round(a, 1), "roof_fraction": round(roof / a, 3),
            "wall_fraction": round(wall / a, 3)}
    span = float(zrel[faces].max() - zrel[faces].min())
    if span < MIN_HEIGHT_SPAN_M:
        return False, f"height_span<{MIN_HEIGHT_SPAN_M}", {
            "area_m2": round(a, 1), "roof_fraction": round(roof / a, 3),
            "wall_fraction": round(wall / a, 3),
            "height_span_m": round(span, 1)}
    obs = int((evi[faces] == 1).sum())
    if obs < MIN_OBSERVED_FACES:
        return False, "no_observed_face", {
            "area_m2": round(a, 1), "roof_fraction": round(roof / a, 3),
            "wall_fraction": round(wall / a, 3),
            "height_span_m": round(span, 1)}
    return True, "", {"area_m2": round(a, 1), "roof_fraction": round(roof / a, 3),
                      "wall_fraction": round(wall / a, 3),
                      "height_span_m": round(span, 1),
                      "observed_faces": obs,
                      "inferred_faces": int((evi[faces] == 2).sum())}


def vehicle_bodies(adj_pairs, mask, fc, zrel, area, evi):
    """Connected components over vehicle faces with size gates."""
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return [], []
    in_set = np.zeros(len(mask), bool)
    in_set[idx] = True
    both = in_set[adj_pairs[:, 0]] & in_set[adj_pairs[:, 1]]
    radj = adj_pairs[both]
    seen = np.zeros(len(mask), bool)
    bodies, rejects = [], []
    adj = {}
    for a, b in radj:
        adj.setdefault(int(a), []).append(int(b))
        adj.setdefault(int(b), []).append(int(a))
    for f0 in idx:
        if seen[f0]:
            continue
        stack = [int(f0)]
        seen[f0] = True
        comp = []
        while stack:
            f = stack.pop()
            comp.append(f)
            for w in adj.get(f, ()):  # deterministic via sorted adjacency
                if not seen[w]:
                    seen[w] = True
                    stack.append(w)
        comp = np.sort(np.asarray(comp, np.int64))
        a = float(area[comp].sum())
        # raw z span: a ground fill artifact under a body must not fake height
        span = float(fc[comp, 2].max() - fc[comp, 2].min())
        if a < VEH_MIN_AREA_M2:
            rejects.append((comp, f"area<{VEH_MIN_AREA_M2}"))
        elif a > VEH_MAX_AREA_M2:
            rejects.append((comp, f"area>{VEH_MAX_AREA_M2}"))
        elif span > VEH_MAX_SPAN_M:
            rejects.append((comp, f"span>{VEH_MAX_SPAN_M}"))
        else:
            bodies.append(comp)
    bodies.sort(key=lambda c: (round(float(fc[c, 0].mean()), 1),
                               round(float(fc[c, 1].mean()), 1)))
    return bodies, rejects


def _camera_of(entry, poses_region):
    """R05 semantics duplicated from gate3_vote.camera_of."""
    K = entry.get("K") or poses_region["K"]
    D = entry.get("D")
    if D is None:
        D = poses_region.get("D")
    if D is None:
        D = K[4:8]
    wh = entry.get("wh") or poses_region["wh"]
    if np.isscalar(wh):
        wh = [wh, wh]
    return np.asarray(K, float), np.asarray(D, float), tuple(wh)


def best_view_for(centroid, frames_csv, poses_region):
    """Pick the frame whose camera sees the body centroid most head-on."""
    import cv2
    rows = [r for r in csv.DictReader(open(frames_csv, encoding="utf-8"))
            if r["split"] == "train"]
    c = np.asarray(centroid, float)
    best, best_key = None, None
    for r in rows:
        e = poses_region["frames"].get(r["filename"])
        if e is None:
            continue
        K, D, wh = _camera_of(e, poses_region)
        R = np.asarray(e["R_wc"], float)
        C = np.asarray(e["C"], float)
        xc = R @ (c - C)
        if xc[2] <= 0.1:
            continue
        mat = np.array([[K[0], 0, K[2]], [0, K[1], K[3]], [0, 0, 1]])
        uv = cv2.projectPoints(xc.reshape(1, 3), np.zeros(3), np.zeros(3),
                               mat, D)[0][:, 0]
        u, v = float(uv[0, 0]), float(uv[0, 1])
        inb = float(u >= 0 and v >= 0 and u < wh[0] and v < wh[1])
        if inb <= 0:
            continue
        dist = float(np.linalg.norm(c - C))
        key = (-inb, dist)  # most in-bounds, then nearest
        if best_key is None or key < best_key:
            best_key = key
            best = (f'{r["flight"]}/{r["filename"]}', e, K, D, wh, inb, dist)
    return best


def overlay_best_view(path, photo_root, Vloc, view):
    """Project the body's vertices into its best original photo; red dots."""
    from PIL import Image, ImageFilter
    rel, e, K, D, wh, _, _ = view
    R = np.asarray(e["R_wc"], float)
    C = np.asarray(e["C"], float)
    import cv2
    xc = (R @ (Vloc - C).T).T
    ok = xc[:, 2] > 0.1
    mat = np.array([[K[0], 0, K[2]], [0, K[1], K[3]], [0, 0, 1]])
    uv = cv2.projectPoints(xc, np.zeros(3), np.zeros(3), mat, D)[0][:, 0]
    src = os.path.join(photo_root, rel)
    im = Image.open(src).convert("RGB")
    W0, H0 = im.size
    im.thumbnail((2048, 2048))
    Wt, Ht = im.size
    ui = (uv[:, 0] * Wt / W0).astype(np.int64)
    vi = (uv[:, 1] * Ht / H0).astype(np.int64)
    keep = ok & (ui >= 0) & (ui < Wt) & (vi >= 0) & (vi < Ht)
    ui, vi = ui[keep], vi[keep]
    arr = np.asarray(im).copy()
    if len(ui):
        if len(ui) > 60000:
            sel = np.random.default_rng(7).choice(len(ui), 60000, replace=False)
            ui, vi = ui[sel], vi[sel]
        arr[vi, ui, 0] = 255
        arr[vi, ui, 1] = 30
        arr[vi, ui, 2] = 30
    Image.fromarray(arr).filter(ImageFilter.MaxFilter(3)).save(path, quality=88)
    return int(keep.sum())


def write_ply(path, V, F):
    with open(path, "wb") as f:
        f.write(b"ply\nformat binary_little_endian 1.0\n")
        f.write(f"element vertex {len(V)}\n".encode())
        f.write(b"property float x\nproperty float y\nproperty float z\n")
        f.write(f"element face {len(F)}\n".encode())
        f.write(b"property list uchar int vertex_indices\nend_header\n")
        f.write(V.astype(np.float32).tobytes())
        idx = F.astype("<i4")
        dt = np.dtype([("n", "u1"), ("v", "<i4", (3,))])
        data = np.empty(len(F), dt)
        data["n"] = 3
        data["v"] = idx
        f.write(data.tobytes())


def compute_instances(V, F, lab, evi, conf, bid=1, vid=7, local_ground=None):
    """Pure geometry/label analysis -> (inst, vinst, rows, stats, fc).

    inst/vinst: per-face instance ids (0 = none).  rows: one dict per
    candidate body (accepted or rejected, with the gate reason).
    """
    tri = V[F]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(fn, axis=1) / 2.0
    nz = np.abs(fn[:, 2] / np.maximum(np.linalg.norm(fn, axis=1), 1e-12))
    fc = tri.mean(axis=1)
    if local_ground is not None:
        gz = np.asarray(local_ground)
        if gz.shape != (len(F),) or np.isinf(gz).any():
            raise ValueError("invalid local ground")
    else:
        ground = vote_ops.GroundGrid(V, cell=GROUND_CELL, radius=GROUND_RADIUS,
                                     percentile=GROUND_PCT)
        gx = np.clip(((fc[:, 0] - ground.x0) / ground.cell).astype(np.int64),
                     0, ground.nx - 1)
        gy = np.clip(((fc[:, 1] - ground.y0) / ground.cell).astype(np.int64),
                     0, ground.ny - 1)
        zc = ground.grid[gy, gx]
        zf = ground.filled[gy, gx]
        gz = np.where(np.isfinite(zc), zc, zf)
    zrel = np.where(np.isfinite(gz), fc[:, 2] - gz, 0.0)
    adj = vote_ops.face_adjacency_lean(F).astype(np.int64)

    mask_b = lab == bid
    seeds = mask_b if local_ground is None else mask_b & (zrel >= CORE_MIN_TOP_RELM)
    cores = roof_cores(fc, nz, zrel, seeds, area)
    claim, _ = partition_by_cores(adj, mask_b, cores)
    rows = []
    inst = np.zeros(len(F), np.int64)   # building instance per face
    kept, rejected = 0, 0
    for cid in range(1, len(cores) + 1):
        faces = np.flatnonzero(claim == cid)
        if not len(faces):
            continue
        ok, reason, st = gate_body(nz, zrel, area, faces, evi)
        row = dict(n_faces=len(faces), **st,
                   centroid_x=round(float(fc[faces, 0].mean()), 2),
                   centroid_y=round(float(fc[faces, 1].mean()), 2),
                   centroid_z=round(float(fc[faces, 2].mean()), 2),
                   mean_confidence=round(float(conf[faces].mean()), 3))
        if ok:
            kept += 1
            inst[faces] = kept
            rows.append(dict(instance_id=kept, kind="building", status="accepted", **row))
        else:
            rejected += 1
            rows.append(dict(instance_id=0, kind="building",
                             status=f"reject:{reason}", **row))

    vinst = np.zeros(len(F), np.int64)
    vbodies, vrej = vehicle_bodies(adj, lab == vid, fc, zrel, area, evi)
    for i, comp in enumerate(vbodies, 1):
        vinst[comp] = i
        rows.append(dict(instance_id=i, kind="vehicle", status="accepted",
                         n_faces=len(comp),
                         area_m2=round(float(area[comp].sum()), 1),
                         centroid_x=round(float(fc[comp, 0].mean()), 2),
                         centroid_y=round(float(fc[comp, 1].mean()), 2),
                         centroid_z=round(float(fc[comp, 2].mean()), 2),
                         mean_confidence=round(float(conf[comp].mean()), 3)))
    for comp, reason in vrej:
        rows.append(dict(instance_id=0, kind="vehicle",
                         status=f"reject:{reason}",
                         n_faces=len(comp),
                         area_m2=round(float(area[comp].sum()), 1),
                         centroid_x=round(float(fc[comp, 0].mean()), 2),
                         centroid_y=round(float(fc[comp, 1].mean()), 2),
                         centroid_z=round(float(fc[comp, 2].mean()), 2),
                         mean_confidence=round(float(conf[comp].mean()), 3)))

    stats = {"faces": int(len(F)), "roof_cores": len(cores),
             "buildings_accepted": kept, "buildings_rejected": rejected,
             "vehicles_accepted": len(vbodies), "vehicles_rejected": len(vrej)}
    return inst, vinst, rows, stats, fc


def run():
    t_all = time.time()
    if not MESH_MANIFEST:
        raise ValueError("MESH_MANIFEST is required for macro7 instances")
    if not FRAMES_CSV:
        raise ValueError("FRAMES_CSV is required (best views + provenance)")
    table = ClassTable(load_vocab(VOCAB_PATH))
    bid = table.cid["building"]
    vid = table.cid["vehicle"]
    poses_all = json.load(open(os.path.join(GATE, "gate3", "poses_local.json"),
                               encoding="utf-8"))
    os.makedirs(OUT, exist_ok=True)
    summary = {"vocab": {"version": table.version, "sha256": table.digest},
               "regions": {}}
    for tag in REGIONS:
        t0 = time.time()
        V, F, entry, M = load_mesh_entry(MESH_MANIFEST, tag)
        z = load_attributes(os.path.join(VOTE, f"{tag}_04_mesh_attributes.npz"), F)
        lab = z["label_id"].astype(np.int64)
        evi = z["evidence_type"].astype(np.int64)
        conf = z["confidence"].astype(np.float64)
        if str(z["vocab_sha256"][0]) != table.digest:
            raise ValueError("vocab sha mismatch between attributes and config")

        if "mesh_digest" in z and str(z["mesh_digest"][0]) != entry["digest"]:
            raise ValueError("attribute mesh digest mismatch")
        ground = z["local_ground_z"] if "local_ground_z" in z else None
        if ground is not None and ("mesh_digest" not in z or "mesh_to_local" not in z
                                   or not np.array_equal(z["mesh_to_local"], M)):
            raise ValueError("local ground transform not bound to this mesh")
        inst, vinst, rows, reg_stats, fc = compute_instances(
            V, F, lab, evi, conf, bid=bid, vid=vid, local_ground=ground)
        kept = reg_stats["buildings_accepted"]
        rejected = reg_stats["buildings_rejected"]
        vbodies = [r for r in rows if r["kind"] == "vehicle" and r["status"] == "accepted"]
        vrej = [r for r in rows if r["kind"] == "vehicle" and r["status"].startswith("reject")]

        # per-instance object packages
        poses_region = poses_all[tag]
        photo_root = os.environ.get("PHOTO_ROOT") or PROJECT["photo_root"]
        finder = None
        if ground is not None:
            from visible_masks import ViewFinder
            finder = ViewFinder(V, F, FRAMES_CSV, poses_region, tag, photo_root,
                                CFG["m3"]["object_views"])
        pkg_dir = os.path.join(OUT, "instances")
        os.makedirs(pkg_dir, exist_ok=True)
        for r in rows:
            if r["kind"] == "building" and r["status"] == "accepted":
                faces = np.flatnonzero(inst == r["instance_id"])
            elif r["kind"] == "vehicle" and r["status"] == "accepted":
                faces = np.flatnonzero(vinst == r["instance_id"])
            else:
                continue
            vid_id = r["instance_id"]
            sub = os.path.join(pkg_dir, f"{tag}_{'b' if r['kind'] == 'building' else 'v'}{vid_id}")
            os.makedirs(sub, exist_ok=True)
            used = np.unique(F[faces])
            remap = np.full(len(V), -1, np.int64)
            remap[used] = np.arange(len(used))
            write_ply(os.path.join(sub, "mesh.ply"), V[used], remap[F[faces]])
            with open(os.path.join(sub, "source_faces.csv"), "w", newline="") as f:
                f.write("source_face_index\n")
                f.write("\n".join(str(int(i)) for i in faces) + "\n")
            if finder is not None:
                r.update(finder.package(faces, sub))
            else:
                view = best_view_for(V[used].mean(axis=0), FRAMES_CSV, poses_region)
                if view is not None:
                    n = overlay_best_view(os.path.join(sub, "best_view.jpg"), photo_root,
                                          V[used], view)
                    r["best_view"] = view[0]
                    r["best_view_verts_in_frame"] = n
                else:
                    r["best_view"] = None
            with open(os.path.join(sub, "stats.json"), "w") as stream:
                json.dump(r, stream, indent=1)

        # overview PNG
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            rng = np.random.default_rng(11)
            fig, ax = plt.subplots(figsize=(13, 10), dpi=150)
            other = (inst == 0) & (vinst == 0)
            ax.scatter(fc[other, 0], fc[other, 1], s=0.3, c="#c8c8c8", alpha=0.35,
                       linewidths=0)
            cmap = plt.get_cmap("tab20")
            for r in rows:
                if r["kind"] == "building" and r["status"] == "accepted":
                    m = inst == r["instance_id"]
                    ax.scatter(fc[m, 0], fc[m, 1], s=0.6, color=cmap(r["instance_id"] % 20),
                               alpha=0.9, linewidths=0,
                               label=f"b{r['instance_id']} A={r['area_m2']:.0f}m2")
                if r["kind"] == "vehicle" and r["status"] == "accepted":
                    m = vinst == r["instance_id"]
                    ax.scatter(fc[m, 0], fc[m, 1], s=6, c="red", marker="s",
                               alpha=0.95, linewidths=0)
            ax.set_aspect("equal")
            ax.legend(loc="upper right", fontsize=7, markerscale=6)
            ax.set_title(f"{tag} building/vehicle instances (top view)")
            fig.savefig(os.path.join(OUT, f"{tag}_05_instances_overview.png"),
                        bbox_inches="tight")
            plt.close(fig)
        except Exception as e:  # noqa: BLE001
            print("overview plot skipped:", e)

        with open(os.path.join(OUT, f"{tag}_05_instances.npz"), "wb") as f:
            np.savez_compressed(
                f, building_instance_id=inst.astype(np.int32),
                vehicle_instance_id=vinst.astype(np.int32),
                face_count=np.array([len(F)], np.int64),
                face_order_sha1=np.array(
                    [hashlib.sha1(F.astype("<i8").tobytes()).hexdigest()]),
                vocab_sha256=np.array([table.digest]),
                vocab_version=np.array([table.version]),
                mesh_digest=np.array([entry["digest"]]),
            )
        with open(os.path.join(OUT, f"{tag}_building_index.csv"), "w",
                  newline="", encoding="utf-8") as f:
            fields = list(dict.fromkeys(k for row in rows for k in row))
            w = csv.DictWriter(f, fieldnames=fields or ["instance_id", "kind", "status"])
            w.writeheader()
            w.writerows(rows)
        summary["regions"][tag] = {
            "faces": int(len(F)), "roof_cores": reg_stats["roof_cores"],
            "missing_views": sum(1 for r in rows if r["status"] == "accepted"
                                 and not r.get("best_view")),
            "buildings_accepted": kept, "buildings_rejected": rejected,
            "vehicles_accepted": len(vbodies), "vehicles_rejected": len(vrej),
            "elapsed_s": round(time.time() - t0, 1)}
        print(f"[{tag}] cores={reg_stats['roof_cores']} buildings={kept}({rejected} rej) "
              f"vehicles={len(vbodies)}({len(vrej)} rej) "
              f"{round(time.time() - t0)}s rss={memory_rss_mb()}MB", flush=True)
    summary["elapsed_s"] = round(time.time() - t_all, 1)
    summary["peak_rss_mb"] = memory_rss_mb()
    return summary


def main():
    t0 = time.time()
    started = {"stage": "building_instances",
               "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
               "env": {k: os.environ.get(k) for k in
                       ("VOTE_OUT", "INST_OUT", "MESH_MANIFEST", "FRAMES_CSV",
                        "GATE_DIR", "REGIONS", "VOTE_VOCAB_PROFILE")}}
    try:
        summary = run()
        write_run_meta(OUT, CFG, "building_instances", inputs=started["env"],
                       extra={"state": "complete", "summary": summary,
                              "elapsed_s": round(time.time() - t0, 1)})
        return 0
    except Exception as e:  # noqa: BLE001
        failure = dict(started, status="failed", error=f"{type(e).__name__}: {e}",
                       traceback=traceback.format_exc())
        json.dump(failure, open(os.path.join(OUT, "instances_failure.json"), "w",
                                encoding="utf-8"), ensure_ascii=False, indent=2)
        write_run_meta(OUT, CFG, "building_instances", inputs=started["env"],
                       extra={"state": "failed", "error": failure["error"]})
        print(f"FAILED: {failure['error']}", file=sys.stderr, flush=True)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
