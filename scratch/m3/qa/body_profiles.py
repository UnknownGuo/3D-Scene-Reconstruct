"""Audit building candidates with horizontal sections and a top-down roof sample.

This produces no new geometry or instance assignments. Every source face keeps
its original class and ownership. A visible wall does not establish enclosure.
Section rays are local to a single candidate. They do not cross to other IDs.
"""

from pathlib import Path
import argparse

import numpy as np
from scipy import ndimage as ndi

from scratch.m3.qa import (
    body_audit as bodies,
    core_checkpoints as core,
    zone_summary as zones,
)
from scratch.m3.refine.terrain_grid import xy_of
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest

LEVELS = (0.25, 0.50, 0.75)
SPOKES = 72


def segments(tri, z):
    """Half-open intersection with a horizontal plane. Ignore point touches."""
    tri = np.asarray(tri, float)
    if (
        tri.shape != (len(tri), 3, 3)
        or not np.isfinite(tri).all()
        or not np.isfinite(z)
    ):
        raise ValueError("invalid section")
    below = tri[:, :, 2] < z
    valid = below.any(1) & ~below.all(1)
    ids = np.flatnonzero(valid)
    v = tri[ids]
    after = np.roll(v, -1, axis=1)
    cross = (v[:, :, 2] < z) != (after[:, :, 2] < z)
    p, q = v[cross], after[cross]
    t = (z - p[:, 2]) / (q[:, 2] - p[:, 2])
    line = (p[:, :2] + (q[:, :2] - p[:, :2]) * t[:, None]).reshape(-1, 2, 2)
    take = np.any(line[:, 0] != line[:, 1], axis=1)
    return line[take], ids[take]


def radial(line, center, spokes):
    if (
        len(center) != 2
        or not np.isfinite(center).all()
        or not isinstance(spokes, int)
        or spokes < 4
        or spokes % 4
    ):
        raise ValueError("invalid angular sampling")
    if not len(line):
        return np.full(spokes, -1, int), np.full(spokes, np.inf)
    # Sector 0 is centred on +X. Use half-step offsets to avoid axis ties.
    angle = (np.arange(spokes) + 0.5) * 2 * np.pi / spokes - np.pi / 4
    u = np.column_stack((np.cos(angle), np.sin(angle)))
    a = line[:, 0] - center
    d = line[:, 1] - line[:, 0]
    denom = u[:, 0, None] * d[:, 1] - u[:, 1, None] * d[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        distance = (a[:, 0] * d[:, 1] - a[:, 1] * d[:, 0]) / denom
        t = (u[:, 1, None] * a[:, 0] - u[:, 0, None] * a[:, 1]) / denom
    hit = (
        (np.abs(denom) > 1.0e-12)
        & (t >= 0)
        & (t <= 1)
        & (distance > 0)
        & np.isfinite(distance)
    )
    nearest = np.where(hit, distance, np.inf)
    ind = nearest.argmin(1)
    dist = nearest.min(1)
    ind[~np.isfinite(dist)] = -1
    return ind, dist


def section(tri, ids, level, center, ev, nz, cut):
    lines, local = segments(tri, level)
    which, _ = radial(lines, center, SPOKES)
    visible = which >= 0
    hits = np.full(SPOKES, -1, int)
    hits[visible] = ids[local[which[visible]]]
    wall = visible & (nz[hits] <= cut)
    observed = wall & (ev[hits] == 1)
    sectors = observed.reshape(4, -1).sum(1).tolist()
    return dict(
        hit=int(visible.sum()),
        wall=int(wall.sum()),
        observed_wall=int(observed.sum()),
        quadrants=sectors,
    ), np.where(observed, hits, -1)


def middle(mask):
    if not mask.any():
        return None
    y, x = np.where(mask)
    yy, xx = y.min(), x.min()
    sub = mask[yy : y.max() + 1, xx : x.max() + 1]
    components, n = ndi.label(sub)
    large = components == (1 + np.argmax(np.bincount(components.ravel())[1:]))
    distance = ndi.distance_transform_edt(np.pad(large, 1))[1:-1, 1:-1]
    options = np.column_stack(np.where(distance == distance.max()))
    med = np.median(np.column_stack(np.where(large)), axis=0)
    pick = options[np.argmin(((options - med) ** 2).sum(1))] + [yy, xx]
    return tuple(map(int, pick)), int(large.sum()), int(n)


def support(row, cfg):
    """Diagnostic evidence flags independent of the official assignment."""
    bands = row["sections"]
    return dict(
        observed_roof_area=row["direct_top_m2"] >= cfg["core_min_area_m2"],
        all_quadrants=bool(
            len(bands) == len(LEVELS) and all(min(k["quadrants"]) > 0 for k in bands)
        ),
        area=row["surface_m2"] >= cfg["min_area_m2"],
        walls=row["wall_fraction"] >= cfg["min_wall_fraction"],
        span=row["span_m"] >= cfg["min_height_span_m"],
        observed=row["observed_faces"] >= cfg["min_observed_faces"],
    )


def describe(v, f, g, t, ids, xyz, area, nz, rel, ev, top_core, c, cfg):
    key = c["core"]
    levels = c["z_p02_p50_p98_m"]
    z0, _, z1 = levels
    mid = (z0 + z1) / 2
    cut = cfg["roof_abs_nz"]
    footprint = top_core == key
    jf, ix = np.where(footprint)
    face = t["face"][jf, ix]
    use = (nz[face] > cut) & (t["top"][jf, ix] >= mid)
    roof = np.zeros_like(footprint)
    roof[jf[use], ix[use]] = True
    cell = g["step"] ** 2
    row = dict(
        core=int(key),
        official=c["building"],
        gate=c["gate"],
        height_p98_m=c["height_p98_m"],
        gate_roof_fraction=c["gate_roof_fraction"],
        surface_m2=float(area[ids].sum()),
        wall_fraction=float(area[ids[nz[ids] <= cut]].sum() / area[ids].sum()),
        span_m=float(np.ptp(rel[ids])),
        observed_faces=int((ev[ids] == 1).sum()),
        top_m2=float(footprint.sum() * cell),
        upper_top_m2=float(roof.sum() * cell),
        direct_top_m2=float((ev[face[use]] == 1).sum() * cell),
        sections=[],
        largest_top_m2=0.0,
        components=0,
    )
    points = []
    anchor = middle(roof)
    if anchor is None:
        return row, points
    (iy, ix), large, n = anchor
    row.update(largest_top_m2=large * cell, components=n)
    center = xy_of(np.array([iy * g["nx"] + ix]), g)[0]

    def point(index, p, kind):
        points.append(
            dict(
                id=f"C{key:02d}-{kind}",
                face=int(index),
                xyz=list(map(float, p)),
                core=int(key),
                kind=kind,
                observed=bool(ev[index] == 1),
            )
        )

    point(t["face"][iy, ix], [*center, t["top"][iy, ix]], "roof")
    tri = v[f[ids]].astype(float)
    for ratio in LEVELS:
        z = z0 + ratio * (z1 - z0)
        stats, hits = section(tri, ids, z, center, ev, nz, cut)
        row["sections"].append(stats)
        if ratio != 0.50:
            continue
        # One real triangle per direction. Never move a missed ray to another side.
        for side, ray in enumerate(hits.reshape(4, -1)):
            choices = np.flatnonzero(ray >= 0)
            if not len(choices):
                continue
            j = choices[np.argmin(np.abs(choices - (len(ray) - 1) / 2))]
            face_id = ray[j]
            point(face_id, xyz[face_id], "wall" + str(side + 1))
    return row, points


def run(root, coverage, bdir, out):
    import building_instances as bi

    if out.exists():
        raise FileExistsError(out)
    d, g, t, _, _, _ = zones.verify(root, coverage)
    cat = load_json(bdir / "catalog.json")
    data = bodies.read(root / "bound/mesh_manifest.json", root / "semantic")
    if (
        d["binding"] != data.binding
        or cat["binding"] != data.binding
        or cat["gates"] != digest(Path(bi.__file__))
        or cat["region"] != d["coverage"]
        or cat["sha256"] != digest(bdir / "cores.npz")
    ):
        raise ValueError("unbound candidates")
    with (
        np.load(bdir / "cores.npz", allow_pickle=False) as a,
        np.load(root / "product/faces.npz", allow_pickle=False) as p,
    ):
        idx = a["candidate"]
        inst = p["building_instance_id"]
        ev = p["evidence_type"]
        core.membership(cat["candidates"], p["label_id"], idx, inst)
        if not np.array_equal(inst, data.data["building_instance_id"]):
            raise ValueError("official IDs changed")
    xyz, area, nz, h = bodies.geometry(data)
    top = np.where(t["face"] >= 0, idx[t["face"]], 0)
    rows = []
    anchors = []
    for i, ids in bodies.groups(idx):
        c = cat["candidates"][int(i) - 1]
        if c["core"] != i or c["faces"] != len(ids):
            raise ValueError("wrong core or face group")
        ok, reason, _ = bi.gate_body(nz, h, area, ids, data.data["evidence_type"])
        if ok != bool(c["building"]) or c["gate"] != (
            "accepted" if ok else "reject:" + reason
        ):
            raise ValueError("gate result changed")
        if (
            bodies.summarize(
                xyz[ids],
                area[ids],
                nz[ids],
                h[ids],
                data.data["evidence_type"][ids],
                bi.ROOF_ABS_NZ,
            )["z_p02_p50_p98_m"]
            != c["z_p02_p50_p98_m"]
        ):
            raise ValueError("slicing heights changed")
        row, pts = describe(
            data.v, data.f, g, t, ids, xyz, area, nz, h, ev, top, c, bi.GATES
        )
        row["evidence"] = support(row, bi.GATES)
        rows.append(row)
        anchors.extend(pts)
    if (
        len(rows) != len(cat["candidates"])
        or sum(r["official"] is not None for r in rows) != cat["summary"]["accepted"]
    ):
        raise ValueError("missing candidate profiles")
    out.mkdir(parents=True)
    report = dict(
        code=digest(Path(__file__)),
        product=digest(root / "product/manifest.json"),
        gates=cat["gates"],
        config=bi.GATES,
        catalog=digest(bdir / "catalog.json"),
        levels=list(LEVELS),
        spokes=SPOKES,
        profiles=rows,
        note="All original IDs and gates remain fixed. Diagnostic sections at fractions of the face-centre p02 to p98 vertical extent. Radial origin is inside the largest connected top-view roof patch. A hit in four quadrants does not imply a closed, isolated, correct or independent building. Neither direct roof projection nor evidence flags are approval criteria.",
    )
    publish(out / "profiles.json", report)
    publish(
        out / "anchors_private.json",
        dict(
            product=report["product"],
            sources=digest(out / "profiles.json"),
            points=anchors,
        ),
    )
    print(len(rows), "cores", len(anchors), "fixed anchors")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "coverage", "bdir", "out"):
        p.add_argument(key, type=Path)
    run(**vars(p.parse_args()))
