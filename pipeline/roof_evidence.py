"""Propose elevated surfaces independently of class and audit their image support.

Only semantic attributes are derived here. Source triangles, direct observations,
and original vote attributes stay available for comparison.
"""
from pathlib import Path
import argparse
import json

import numpy as np
from common import ClassTable, load_config, load_vocab, write_run_meta, _sha256_file
from vote_ops import face_adjacency_lean


def terrain(vertices, centers, opts):
    """Low occupied-cell quantile within a metric disk, including nonempty roof cells."""
    cell = float(opts["ground_cell_m"])
    radius = float(opts["ground_radius_m"])
    percentile = float(opts["ground_percentile"])
    if cell <= 0 or radius <= 0 or not 0 <= percentile <= 100:
        raise ValueError("invalid ground settings")
    origin = vertices[:, :2].min(0)
    ij = np.floor((vertices[:, :2]-origin)/cell).astype(np.int64)
    w,h = ij.max(0)+1
    grid = np.full((h,w), np.inf, np.float32)
    np.minimum.at(grid, (ij[:,1],ij[:,0]), vertices[:,2])
    cxy = np.floor((centers[:, :2]-origin)/cell).astype(np.int64)
    x = np.clip(cxy[:,0],0,w-1)
    y = np.clip(cxy[:,1],0,h-1)
    occupied, inv = np.unique(y*w+x,return_inverse=True)
    r = int(np.ceil(radius/cell))
    yy,xx = np.mgrid[-r:r+1,-r:r+1]
    disk = (xx**2 + yy**2)*cell**2 <= radius**2
    dx,dy = xx[disk],yy[disk]
    padded = np.pad(grid,r,constant_values=np.inf)
    result = np.full(len(occupied),np.nan)
    # Bound the temporary matrix to about eight MiB.
    step = max(1, (8 << 20) // (grid.itemsize*len(dx)))
    for i in range(0,len(occupied),step):
        sub = occupied[i:i+step,None]
        a = padded[r+sub//w+dy,r+sub%w+dx]
        n = np.isfinite(a).sum(1)
        a.sort(axis=1)
        k = np.floor((n-1).clip(min=0)*percentile/100).astype(int)
        result[i:i+len(sub)] = np.where(n>0,a[np.arange(len(sub)),k],np.nan)
    return result[inv]


def components(n, edges, selected):
    """Return connected elevated patches, never crossing non-manifold edges."""
    parent = np.arange(n)
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for a,b in edges:
        x,y = root(a),root(b)
        if x != y:
            parent[max(x,y)] = min(x,y)
    ids = np.flatnonzero(selected)
    if not len(ids):
        return []
    roots = np.array([root(i) for i in ids])
    order = np.argsort(roots,kind="stable")
    return np.split(ids[order],np.flatnonzero(np.diff(roots[order]))+1)


def propose(vertices, faces, attrs, ids, cfg):
    opts = cfg["building"]
    gates = cfg["roofs"]
    tri = vertices[faces].astype(float)
    center = tri.mean(axis=1)
    cross = np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    norm = np.linalg.norm(cross,axis=1)
    if np.any(norm <= 0) or not np.isfinite(norm).all():
        raise ValueError("invalid triangle")
    area = norm/2
    nz = np.abs(cross[:,2])/norm
    ground = terrain(vertices,center,opts)
    rel = center[:,2]-ground
    label, ev = attrs["label_id"], attrs["evidence_type"]
    direct, views, weights = (attrs[k] for k in ("direct_label_id","all_class_view_count","class_weight"))
    b = ids["building"]
    if (views.shape != (len(faces),len(ids)+1) or weights.shape!=views.shape
            or not np.isfinite(weights).all() or np.any(weights < 0)
            or np.any(views > attrs["valid_view_count"][:,None])
            or not np.array_equal(np.argmax(weights,axis=1),direct)):
        raise ValueError("class votes do not match raw observations")
    enough = views[:,b] >= gates["min_building_views"]
    high = (rel >= opts["core_min_clearance_m"]) & (nz>opts["roof_abs_nz"])
    adj = face_adjacency_lean(faces)
    ab = high[adj].all(axis=1)
    ab &= np.abs(center[adj[:,0],2]-center[adj[:,1],2]) <= gates["max_step_m"]
    sets = components(len(faces),adj[ab],high)
    candidates = [a for a in sets if area[a].sum() >= opts["core_min_area_m2"]]
    wall = (nz<=opts["roof_abs_nz"]) & (direct==b) & enough & (ev==1)
    allowed = np.isin(label,[0]+[ids[c] for c in gates["ground_conflicts"]])
    corrected = np.zeros(len(faces),bool)
    abstain = np.zeros(len(faces),bool)
    owner = np.zeros(len(faces),np.int32)
    patch_rows = []
    # CSR neighbourhood for bounded walks across the eave, not a radial ROI.
    arcs = np.concatenate((adj,adj[:,::-1]))
    arcs = arcs[np.argsort(arcs[:,0])]
    start = np.searchsorted(arcs[:,0],np.arange(len(faces)+1))
    for k,patch in enumerate(candidates,1):
        tagged = set(map(int,patch))
        front = tagged
        for _ in range(gates["boundary_rings"]):
            front = {int(j) for i in front for j in arcs[start[i]:start[i+1],1]} - tagged
            tagged = tagged | front
        hood = np.fromiter(tagged,np.int64)
        supporting = hood[wall[hood]]
        a = area[patch].sum()
        c = np.average(center[patch],weights=area[patch],axis=0)
        # Four sectors around the centroid. Two adjacent roof edges may be visible.
        d = center[supporting,:2]-c[:2]
        sector = np.floor((np.arctan2(d[:,1],d[:,0])+np.pi/4)/(np.pi/2)).astype(int)%4
        sectors = int(np.count_nonzero(np.bincount(sector,weights=area[supporting],minlength=4)
                                       >= gates["min_wall_area_m2"]/4))
        wall_area = float(area[supporting].sum())
        support = float(area[patch][enough[patch]].sum())
        canopy = float(area[patch][label[patch]==ids["woody_vegetation"]].sum()/a)
        p10,p90 = np.percentile(center[patch,2],[10,90])
        failures = []
        if p90-p10 > gates["max_z_spread_m"]:
            failures.append("height_spread")
        if support < gates["min_supported_area_m2"] or support/a < gates["min_supported_fraction"]:
            failures.append("roof_views")
        if wall_area < gates["min_wall_area_m2"] or sectors < gates["min_wall_sectors"]:
            failures.append("facade")
        if canopy > gates["max_canopy_fraction"]:
            failures.append("canopy")
        take = patch[allowed[patch]] if not failures else np.array([],int)
        # Require image support on the face itself. An unsupported conflict
        # abstains, even when its neighbours qualify as a roof.
        abstain[take[(views[take,b] == 0) & (label[take] != 0)]] = True
        take = take[(views[take,b] > 0) & (weights[take,b] > 0)]
        corrected[take] = True
        owner[patch] = k
        patch_rows.append(dict(id=k,center_xyz_m=c.tolist(),faces=len(patch),area_m2=float(a),
                               supported_m2=support,wall_m2=wall_area,sectors=sectors,
                               canopy_fraction=canopy,height_spread_m=float(p90-p10),
                               original_labels=np.bincount(label[patch],minlength=len(ids)+1).tolist(),
                               reject=failures,changed=len(take),
                               abstained=int(abstain[patch].sum())))
    out = {k:np.array(v,copy=True) for k,v in attrs.items()}
    for key in ("label_id","confidence","evidence_type","class_view_count",
                "weight_best","smoothed","propagated_weight"):
        out["source_"+key] = attrs[key]
    out["label_id"][corrected] = b
    out["evidence_type"][corrected] = 2
    # Direct evidence, if present, is the minority image support for this class.
    # Retain zero for a purely inferred face. Never recycle a ground score.
    out["class_view_count"][corrected] = views[corrected,b]
    out["weight_best"][corrected] = weights[corrected,b]
    out["confidence"][corrected] = weights[corrected,b]/np.maximum(weights[corrected].sum(1),1e-12)
    out["smoothed"][corrected] = 0
    out["propagated_weight"][corrected] = 0
    for key in ("label_id","confidence","evidence_type","class_view_count",
                "weight_best","smoothed","propagated_weight"):
        out[key][abstain] = 0
    out.update(roof_patch=owner, roof_inferred=corrected, roof_abstained=abstain,
               local_ground_z=ground.astype(np.float32))
    return out,patch_rows


def write_colors(path, v, f, colors):
    if colors.shape != f.shape or colors.dtype != np.uint8:
        raise ValueError("expected one RGB triplet per face")
    header = f"""ply
format binary_little_endian 1.0
element vertex {len(v)}
property float x
property float y
property float z
element face {len(f)}
property list uchar int vertex_indices
property uchar red
property uchar green
property uchar blue
end_header
"""
    data = np.empty(len(f), dtype=[("n", "u1"), ("v", "<i4", 3), ("rgb", "u1", 3)])
    data["n"], data["v"], data["rgb"] = 3, f, colors
    with path.open("wb") as stream:
        stream.write(header.encode("ascii"))
        v.astype("<f4").tofile(stream)
        data.tofile(stream)


def check_binding(a, logged, entry, table):
    if (a["mesh_digest"].tolist() != [entry["digest"]]
            or any(logged["mesh"].get(k) != entry[k] for k in
                   ("digest", "transform", "units", "up_axis", "coordinate_frame"))
            or logged["face_order_sha1"] != a["face_order_sha1"][0]):
        raise ValueError("mesh/transform mismatch with raw vote")
    if (a["vocab_sha256"].tolist() != [table.digest]
            or a["classes"].tolist() != table.classes or table.ids != list(range(1,8))
            or a["vocab_version"].tolist() != [table.version]):
        raise ValueError("expected the exact macro7 class table")
    if "source_label_id" in a:
        raise ValueError("roof review can only consume raw votes")


def main():
    import building_instances as bi
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("vote", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--tag", default="A")
    args = ap.parse_args()
    prefix = args.tag+"_04_"
    src = args.vote/(prefix+"mesh_attributes.npz")
    logged = json.loads((args.vote/(prefix+"stats.json")).read_text())
    v, f, entry, matrix = bi.load_mesh_entry(args.manifest, args.tag)
    with bi.load_attributes(src, f) as data:
        attrs = dict(data)
    table = ClassTable(load_vocab(bi.VOCAB_PATH))
    check_binding(attrs, logged, entry, table)
    cfg = load_config()
    args.out.mkdir(parents=True, exist_ok=False)
    inputs = dict(raw_sha256=_sha256_file(src), mesh_digest=entry["digest"],
                  matrix=matrix.tolist(), vocab_sha256=table.digest,
                  script_sha256=_sha256_file(__file__), manifest_sha256=_sha256_file(args.manifest))
    write_run_meta(args.out, cfg, "roof_evidence", inputs=inputs, extra={"state": "running"})
    result, patches = propose(v, f, attrs, table.cid, cfg["m3"])
    result["mesh_to_local"] = matrix
    result["raw_vote_sha256"] = np.array([inputs["raw_sha256"]])
    dest = args.out/(prefix+"mesh_attributes.npz")
    np.savez_compressed(dest, **result)
    lab = result["label_id"]
    ev = result["evidence_type"]
    pal_evi = np.asarray([(150,150,150), (60,180,60), (240,200,60)], np.uint8)
    write_colors(args.out/(prefix+"mesh_semantic.ply"), v, f, table.palette()[lab])
    write_colors(args.out/(prefix+"mesh_evidence.ply"), v, f, pal_evi[ev])
    stats = dict(faces=len(f), candidates=len(patches),
                 accepted=sum(not p["reject"] for p in patches),
                 inferred_building=int(result["roof_inferred"].sum()),
                 abstained=int(result["roof_abstained"].sum()),
                 evidence_before=np.bincount(attrs["evidence_type"],minlength=3).tolist(),
                 evidence_after=np.bincount(ev,minlength=3).tolist(),
                 labels_before=np.bincount(attrs["label_id"],minlength=8).tolist(),
                 labels_after=np.bincount(lab,minlength=8).tolist())
    report = {"summary": stats, "patches": patches, "inputs": inputs}
    (args.out/"roof_review.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    write_run_meta(args.out, cfg, "roof_evidence", inputs=inputs,
                   extra=dict(state="complete", summary=stats, output_sha256=_sha256_file(dest)))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
