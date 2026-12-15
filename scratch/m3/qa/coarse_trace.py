"""Link depth columns, fusion footprints, retained samples and true mesh hits.

Full footprint tallies are separate from the fixed-stride sight-line sample.
No change to the production mesh, class assignments or camera calibration.
"""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scratch.m3.qa import (
    depth_columns as dc,
    view_support,
    zone_summary,
    fusion_overlap,
)
from scratch.m3.qa.surface_audit import region_codes, REGIONS
from scratch.m3.refine import cloud, geometry, terrain_grid
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest


def near_points(path, meta, grid, top, mat):
    if digest(path) != meta["sha256"]:
        raise ValueError("changed filtered samples")
    v = cloud.read_cloud(path)
    if len(v) != meta["retained"]:
        raise ValueError("wrong filtered count")
    delta = np.full(top.shape, np.inf, "f")
    seen = np.zeros(top.shape, bool)
    for j in range(0, len(v), 250000):
        xyz = cloud.xyz(v[j : j + 250000]) @ mat[:3, :3].T + mat[:3, 3]
        if not np.isfinite(xyz).all():
            raise ValueError("nonfinite cloud")
        add_points(grid, top, xyz, seen, delta)
    return seen, delta


def add_points(grid, top, xyz, seen, delta):
    y, x, ok = terrain_grid.locations(xyz[:, :2], grid)
    if not ok.all():
        raise ValueError("samples outside filtering grid")
    seen[y, x] = True
    use = np.isfinite(top[y, x])
    row = y[use], x[use]
    np.minimum.at(delta, row, np.abs(xyz[use, 2] - top[row]))


def sample(g, top, reg, stride):
    if stride < 1 or not isinstance(stride, int) or stride > min(top.shape):
        raise ValueError("invalid sampling stride")
    # Use the same subcell within each 2 m parent. No shift towards a surface.
    mark = np.zeros(top.shape, bool)
    j = (stride - 1) // 2
    mark[j::stride, j::stride] = True
    mask = mark & np.isfinite(top) & np.isin(reg, REGIONS["E"])
    flat = np.flatnonzero(mask)
    pos = np.column_stack((terrain_grid.xy_of(flat, g), top.ravel()[flat]))
    return mask, pos


def ranges(uv, z, valid, k, d, n):
    idx = np.flatnonzero(valid)
    x, y = np.floor(uv[idx]).astype(int).T
    dep = d[y, x]
    norm = np.sum(n[:, y, x] ** 2, axis=0)
    good = (dep > 0) & (norm > 0.9**2) & (norm < 1.1**2)
    if not np.isfinite(dep).all() or not np.isfinite(norm).all():
        raise ValueError("nonfinite sightline")
    # Convert optical-axis z differences to metres along the predicted ray.
    cos_inv = np.sqrt(1 + np.sum(((uv[idx] - k[2:]) / k[:2]) ** 2, axis=1))
    return idx[good], ((dep - z[idx]) * cos_inv)[good]


def bins(delta, threshold):
    return np.column_stack(
        (delta < -threshold, np.abs(delta) <= threshold, delta > threshold)
    )


def sight(ws, poses, names, mat, receipts, g, top, reg, cfg):
    take, pos = sample(g, top, reg, cfg["sight_stride"])
    tau = cfg["range_differences_m"]
    inside = np.zeros(len(pos), "u2")
    measured = np.zeros_like(inside)
    values = np.zeros((len(tau), len(pos), 3), "u2")
    for j, nm in enumerate(names, 1):
        pose = poses[nm]
        uv, ok, z = view_support.project(pos, mat, pose)
        if not ok.any():
            continue
        inside += ok
        d, n = dc.maps(ws, nm, pose, receipts[nm])
        ids, delta = ranges(uv, z, ok, pose[2], d, n)
        measured[ids] += 1
        for k, t in enumerate(tau):
            values[k, ids] += bins(delta, t)
        del d, n
        if j % 100 == 0:
            print("training ray diagnostics", j, flush=True)
    if (
        np.any(measured > inside)
        or np.any(values.sum(axis=2) != measured)
        or np.any(np.diff(values[:, :, 1].astype(int), axis=0) < 0)
    ):
        raise ValueError("range ledger mismatch")
    return dict(take=take, inside=inside, measured=measured, ranges=values)


def describe(mask, s):
    yes = mask[s["take"]]
    n = s["inside"][yes]
    m = s["measured"][yes]
    out = dict(
        sites=int(n.size),
        no_projection=int((n == 0).sum()),
        projections=int(n.sum()),
        no_depth=int((m == 0).sum()),
        measured=int(m.sum()),
        by_tolerance=[],
    )
    for z in s["ranges"]:
        x = z[yes]
        out["by_tolerance"].append(
            dict(
                nearer=int(x[:, 0].sum()),
                near=int(x[:, 1].sum()),
                farther=int(x[:, 2].sum()),
                no_near=int((x[:, 1] == 0).sum()),
                at_least_three=int((x[:, 1] >= 3).sum()),
                majority_nearer=int(((x[:, 0].astype("i4") * 2 > m) & (m >= 3)).sum()),
                at_least_three_measured=int((m >= 3).sum()),
            )
        )
    return out


def effects(mask, v, s, cfg):
    if mask.shape != v["top"].shape or mask.dtype.kind != "b":
        raise ValueError("misaligned footprint")
    d = v["count"][mask]
    groups = v["groups"][mask]
    f = groups > 0
    p = v["kept"][mask]
    h = np.isfinite(v["top"][mask])
    a = v["delta_z"][mask]
    if np.any(p & ~f) or np.any(np.isfinite(a) != (p & h)) or np.any(a < 0):
        raise ValueError("invalid filtered footprint")
    support = a <= cfg["z_tolerance_m"]
    overlap = groups > 1
    crossing = overlap & v["transition"][mask]
    flat = crossing & v["flat"][mask]
    large = v["delta"][mask] > v["alert_m"]
    # Exclusive decomposition of missing coverage, plus support of mesh hits.
    parts = [
        ~h & ~f & (d == 0),
        ~h & ~f & (d > 0),
        ~h & f & ~p,
        ~h & p,
        h & ~f,
        h & f & ~p,
        h & p & ~support,
        h & support,
    ]
    if not np.all(np.sum(parts, axis=0) == 1):
        raise ValueError("broken area decomposition")
    out = dict(
        cells=int(h.size),
        missing=int((~h).sum()),
        depth=int((d > 0).sum()),
        fused=int(f.sum()),
        kept=int(p.sum()),
        overlap=int(overlap.sum()),
        fewer_three=int((d < 3).sum()),
        transition=int(crossing.sum()),
        transition_gap=int((crossing & ~h).sum()),
        other_overlap_gap=int((overlap & ~crossing & ~h).sum()),
        transition_jump=int((crossing & large).sum()),
        flat_transition=int(flat.sum()),
        flat_transition_jump=int((flat & large).sum()),
        fused_no_depth=int((f & (d == 0)).sum()),
    )
    labels = (
        "gap_no_depth_or_fusion",
        "gap_depth_not_fused",
        "gap_fused_not_retained",
        "gap_with_retained",
        "face_no_fusion",
        "face_fused_not_retained",
        "face_far_z",
        "face_near_z",
    )
    out["ledger"] = {k: int(x.sum()) for k, x in zip(labels, parts, strict=True)}
    out["sight"] = describe(mask, s)
    return out


def slicing(v, s, rows, cols):
    k = np.zeros(s["take"].shape, bool)
    k[rows, cols] = True
    use = k[s["take"]]
    vv = {
        name: (val[rows, cols] if isinstance(val, np.ndarray) else val)
        for name, val in v.items()
    }
    ss = dict(
        take=s["take"][rows, cols],
        inside=s["inside"][use],
        measured=s["measured"][use],
        ranges=s["ranges"][:, use],
    )
    return vv, ss


def audit(g, reg, v, s, cfg):
    zones = {
        key: effects(np.isin(reg, REGIONS[key]), v, s, cfg)
        for key in ("E", "EC", "outside", "semantic", "geometry_only")
    }
    w = cfg["tile_m"]
    records = []

    def axis(k):
        return zone_summary.axis(g[k + "0"], g["n" + k], g["step"], w)[0]

    for y, rows in axis("y"):
        for x, cols in axis("x"):
            sel = np.isin(reg[rows, cols], REGIONS["outside"])
            if not sel.any():
                continue
            vv, ss = slicing(v, s, rows, cols)
            records.append(dict(tile=[x, y], **effects(sel, vv, ss, cfg)))

    def check(row, parts):
        if isinstance(row, dict):
            for k, vv in row.items():
                check(vv, [p[k] for p in parts])
        elif isinstance(row, list):
            for j, vv in enumerate(row):
                check(vv, [p[j] for p in parts])
        elif row != sum(parts):
            raise ValueError("double count or omitted area")

    check(zones["outside"], records)
    check(zones["E"], [zones["EC"], zones["outside"]])
    check(zones["E"], [zones["semantic"], zones["geometry_only"]])
    return zones, records


def options(cfg):
    s = cfg["sight_stride"]
    cuts = cfg["range_differences_m"]
    if (
        type(s) is not int
        or s < 1
        or s > 16
        or not len(cuts)
        or not np.isfinite(cuts).all()
        or min(cuts) <= 0
        or not np.all(np.diff(cuts) > 0)
        or not np.isfinite([cfg["tile_m"], cfg["z_tolerance_m"]]).all()
        or cfg["tile_m"] <= 0
        or cfg["z_tolerance_m"] <= 0
    ):
        raise ValueError("bad sight and height settings")


def read_bound(
    root, ws, coverage, inputs, origin, columns, batches, overlap, mesh_only
):
    names, poses, mat, receipts = dc.frozen(ws, inputs, origin)
    c = load_json(columns / "columns.json")
    o = load_json(overlap / "overlap.json")
    fp = root.parent / "surface.json"
    meta = load_json(fp)
    manifest = root / "bound/mesh_manifest.json"
    mesh = load_json(manifest)["meshes"]["A"]
    t = None if mesh_only else load_json(root / "terrain/survey.json")
    plan = load_json(batches / "plan.json")
    batch = load_json(batches / "complete.json")
    cov = digest(coverage / "coverage_masks.npz")
    u = c["binding"]
    digest_p = digest(batches / "plan.json")
    if (
        u["workspace"] != digest(ws / "train_workspace.json")
        or u["workspace"] != plan["parent"]
        or u["origin"] != digest(origin)
        or c["frames"] != len(names)
        or plan["names"] != names
        or not np.array_equal(mat, c["matrix"])
        or not np.array_equal(mat, meta["matrix"])
        or not np.array_equal(mat, mesh["transform"]["matrix"])
        or u["inventory"] != digest(ws / "inventory.json")
        or batch["binding"]["inventory"] != digest(ws / "inventory.csv")
        or batch["binding"]["plan"] != digest_p
        or o["plan"] != digest_p
        or o["complete"] != digest(batches / "complete.json")
        or o["surface"] != digest(fp)
        or o["surface"] != mesh["provenance"]["surface_sha256"]
        or c["config"]["z_limits_m"] != meta["z_limits_m"]
        or u["extent"] != digest(coverage / "coverage_summary.json")
        or digest(Path(mesh["path"])) != mesh["file_sha256"]
        or (
            t is not None
            and (
                t["binding"]["manifest"] != digest(manifest)
                or t["binding"]["mesh"] != mesh["file_sha256"]
                or t["coverage"] != cov
            )
        )
        or u["coverage"] != cov
        or o["coverage"] != cov
        or digest(columns / "frames.npz") != c["sha256"]
        or digest(overlap / "support.npz") != o["sha256"]
    ):
        raise ValueError("foreign mesh, coverage, column or group evidence")
    if mesh_only:
        from building_instances import load_mesh_entry

        vertices, faces, _, _ = load_mesh_entry(manifest, "A")
        g = terrain_grid.subgrid(
            geometry.grid_data(coverage)[0], c["config"]["subcells"]
        )
        face, top, _ = terrain_grid.survey(vertices, faces, g)
        if not np.array_equal(face >= 0, np.isfinite(top)):
            raise ValueError("invalid first hit")
        a = dict(top=top)
        del vertices, faces, face
    else:
        g, a = terrain_grid.load_survey(
            root / "terrain",
            SimpleNamespace(binding=t["binding"], f=range(mesh["faces"])),
        )
    reg = region_codes(*geometry.grid_data(coverage), g)
    with np.load(columns / "frames.npz", allow_pickle=False) as z:
        count = z["count"]
    with np.load(overlap / "support.npz", allow_pickle=False) as z:
        layers = dict(z)
    if (
        g != o["grid"]
        or g != c["grid"]
        or count.shape != reg.shape
        or any(x.shape != reg.shape for x in layers.values())
        or count.dtype.kind != "u"
        or count.max() > len(names)
        or dc.tally(count, reg, g["step"] ** 2, c["config"]["min_views"])
        != c["areas_m2"]
        or fusion_overlap.summarize(
            layers, reg, g["step"] ** 2, o["config"], len(o["groups"])
        )
        != o["summary"]
    ):
        raise ValueError("mismatched diagnostic grids")
    kept, delta_z = near_points(fp.with_suffix(".ply"), meta, g, a["top"], mat)
    layers.update(
        count=count,
        top=a["top"],
        kept=kept,
        delta_z=delta_z,
        alert_m=o["config"]["delta_m"],
    )
    return g, reg, layers, (ws, poses, names, mat, receipts)


def run(
    root,
    ws,
    coverage,
    inputs,
    origin,
    columns,
    batches,
    overlap,
    config,
    out,
    mesh_only=False,
):
    if out.exists():
        raise FileExistsError(out)
    cfg = load_json(config)
    options(cfg)
    g, reg, v, args = read_bound(
        root, ws, coverage, inputs, origin, columns, batches, overlap, mesh_only
    )
    s = sight(*args, g, v["top"], reg, cfg)
    zones, records = audit(g, reg, v, s, cfg)
    out.mkdir(parents=True)
    p = out / "samples.npz"
    np.savez_compressed(p, **s, kept=v["kept"], delta_z=v["delta_z"])
    with np.load(p, allow_pickle=False) as z:
        if (
            any(not np.array_equal(z[k], x) for k, x in s.items())
            or not np.array_equal(z["delta_z"], v["delta_z"])
            or not np.array_equal(z["kept"], v["kept"])
        ):
            raise ValueError("array verification failed")
    bind = dict(
        columns=digest(columns / "columns.json"),
        overlap=digest(overlap / "overlap.json"),
        survey=None if mesh_only else digest(root / "terrain/survey.json"),
        surface=digest(root.parent / "surface.json"),
        mesh=digest(root / "bound/mesh_manifest.json"),
        coverage=digest(coverage / "coverage_masks.npz"),
    )
    publish(
        out / "trace.json",
        dict(
            code=digest(Path(__file__)),
            bindings=bind,
            sha256=digest(p),
            config=cfg,
            cell_m2=g["step"] ** 2,
            alert_m=v["alert_m"],
            zones=zones,
            tiles=records,
            note="Each stage uses horizontal occupancy in the same cell. A retained point can represent a lower surface. Compare to measured top separately. Sight checks project a fixed subset of mesh hits into training maps. A nearer depth is compatible with occlusion, registration error or a wrong surface. No ground truth, interpolation or change to labels.",
        ),
    )
    print("EC", zones["EC"], "tiles", len(records), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in (
        "root",
        "ws",
        "coverage",
        "inputs",
        "origin",
        "columns",
        "batches",
        "overlap",
        "config",
        "out",
    ):
        p.add_argument(arg, type=Path)
    p.add_argument(
        "--mesh-only",
        action="store_true",
        help="Cast first-hit surface rays directly against the verified mesh, without a semantic survey",
    )
    run(**vars(p.parse_args()))
