"""Recover every roof-seeded body, including high-rise rejects, without changing gates."""

import argparse
from collections import Counter
import csv
from pathlib import Path

import numpy as np

from scratch.m3.qa.scene_bundle import groups, read
from scratch.m3.refine.geometry import grid_data, contains
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest


def geometry(b):
    n = len(b.f)
    area = np.empty(n, b.v.dtype)
    vertical = np.empty_like(area)
    xyz = np.empty((n, 3), b.v.dtype)
    for i in range(0, n, 200000):
        sl = slice(i, i + 200000)
        tri = b.v[b.f[sl]]
        cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        norm = np.linalg.norm(cr, axis=1)
        if np.any(norm <= 0) or not np.isfinite(norm).all():
            raise ValueError("invalid triangles")
        area[sl] = norm / 2
        vertical[sl] = abs(cr[:, 2]) / norm
        xyz[sl] = tri.mean(axis=1)
    gz = b.data["local_ground_z"]
    return xyz, area, vertical, np.where(np.isfinite(gz), xyz[:, 2] - gz, 0.0)


def replay(b):
    import building_instances as bi
    import vote_ops

    xyz, area, nz, height = geometry(b)
    mask = b.data["label_id"] == 1
    seeds = mask & (height >= bi.CORE_MIN_TOP_RELM)
    cores = bi.roof_cores(xyz, nz, height, seeds, area)
    # Use the original vertex/face ordering and face IDs, including tie-breaks.
    adj = vote_ops.face_adjacency_lean(b.f)
    claim, _ = bi.partition_by_cores(adj, mask, cores)
    del adj
    return claim.astype(np.int32), xyz, area, nz, height


def check_row(item, ids, assigned, ok, reason, index):
    expected = index if ok else 0
    if (
        int(item["instance_id"]) != expected
        or int(item["n_faces"]) != len(ids)
        or item["status"] != ("accepted" if ok else "reject:" + reason)
        or np.any(assigned[ids] != expected)
    ):
        raise ValueError("gate or source ownership changed")
    return expected


def summarize(xyz, area, nz, height, ev, cut):
    high = (nz > cut) & (height >= 0)
    center = np.average(xyz, axis=0, weights=area)
    rel = xyz[:, :2] - center[:2]
    angle = np.arctan2(rel[:, 1], rel[:, 0])
    sector = np.floor((angle + np.pi / 4) * 2 / np.pi).astype(int) % 4
    low, mid, top = np.percentile(xyz[:, 2], [2, 50, 98])
    wall = nz <= cut
    roof = high & (xyz[:, 2] >= mid)
    return dict(
        mean_xyz=xyz.mean(0).tolist(),
        surface_center=center.tolist(),
        xyz_min=xyz.min(0).tolist(),
        xyz_max=xyz.max(0).tolist(),
        area_m2=float(area.sum()),
        gate_roof_fraction=float(area[nz > cut].sum() / area.sum()),
        z_p02_p50_p98_m=[float(low), float(mid), float(top)],
        height_p98_m=float(np.percentile(height, 98)),
        upper_horizontal_projected_m2=float(area[roof] @ nz[roof]),
        roof_observed_m2=float(area[roof & (ev == 1)].sum()),
        observed_m2=float(area[ev == 1].sum()),
        wall_m2=float(area[wall].sum()),
        observed_wall_by_quadrant_m2=[
            float(area[wall & (ev == 1) & (sector == i)].sum()) for i in range(4)
        ],
    )


def run(root, coverage, out, rays=None, variant="rf1"):
    if variant not in {"rf1", "rf2"}:
        raise ValueError("unrecognized RF variant")
    import building_instances as bi

    b = read(root / "bound/mesh_manifest.json", root / "semantic")
    g, m = grid_data(coverage)
    claim, xyz, area, nz, h = replay(b)
    assigned = b.data["building_instance_id"]
    ev = b.data["evidence_type"]
    catalog = root / "semantic/instances/A_building_index.csv"
    with catalog.open() as stream:
        rows = [v for v in csv.DictReader(stream) if v["kind"] == "building"]
    regions = load_json(coverage / "coverage_summary.json")
    if regions["grid"] != g:
        raise ValueError("domain changed")
    links = []
    if rays:
        data = load_json(rays)
        if (
            data["scene"] != digest(root / variant / "scene.json")
            or data["summary"]["mismatches"]
        ):
            raise ValueError("unbound radio crossings")
        links = data["links"]
    records = []
    n = 0
    for core, ids in groups(claim):
        ok, reason, _ = bi.gate_body(nz, h, area, ids, ev)
        if len(records) >= len(rows):
            raise ValueError("unlisted body")
        n += int(ok)
        item = rows[len(records)]
        accepted = check_row(item, ids, assigned, ok, reason, n)
        details = summarize(
            xyz[ids], area[ids], nz[ids], h[ids], ev[ids], bi.ROOF_ABS_NZ
        )
        if not np.isclose(
            float(item["area_m2"]), details["area_m2"], rtol=0, atol=0.0501
        ):
            raise ValueError("candidate area changed")
        radio = []
        for z in links:
            hits = [q for q in z["crossings"] if claim[q["face"]] == core]
            if not hits:
                continue
            radio.append(
                dict(
                    band=z["band"],
                    second=z["second"],
                    faces=[q["face"] for q in hits],
                    complete=z["support"] == 401,
                    glass_sensitive=bool(
                        "glass" in z["robust"]
                        and any(q["layer"] == "facade" for q in hits)
                    ),
                )
            )
        xy = xyz[ids, :2]
        where = {
            k: float(area[ids[contains(xy, g, m[k])]].sum())
            for k in ("C", "E", "outside")
        }
        records.append(
            dict(
                core=int(core),
                building=accepted or None,
                gate=item["status"],
                faces=len(ids),
                regional_m2=where,
                radio=radio,
                **details,
            )
        )
    if len(records) != len(rows) or np.any((assigned > 0) & (claim == 0)):
        raise ValueError("missing cores")
    categories = np.select(
        [assigned > 0, claim > 0, b.data["label_id"] == 1], [1, 2, 3], default=0
    )
    total = {}
    for k in ("E", "C", "outside", "whole"):
        ids = np.flatnonzero(categories)
        if k != "whole":
            ids = ids[contains(xyz[ids, :2], g, m[k])]
        total[k] = dict(
            zip(
                ("accepted", "rejected", "without_core"),
                np.bincount(categories[ids], weights=area[ids], minlength=4)[
                    1:
                ].tolist(),
            )
        )
    out.mkdir(exist_ok=False, parents=True)
    dst = out / "cores.npz"
    np.savez_compressed(dst, candidate=claim)
    summary = dict(
        accepted=n,
        rejected=len(records) - n,
        gate_counts=dict(Counter(r["gate"] for r in records)),
        area_m2=total,
    )
    info = dict(
        code=digest(Path(__file__)),
        gates=digest(Path(bi.__file__)),
        binding=b.binding,
        sha256=digest(dst),
        region=digest(coverage / "coverage_masks.npz"),
        rays=digest(rays) if rays else None,
        summary=summary,
        candidates=records,
        note="Rejected cores are diagnostic only. Projected area can include overlapping floors. "
        "Wall quadrants do not prove enclosure. A global RF intervention is not causal attribution to a single body.",
    )
    publish(out / "catalog.json", info)
    print(summary)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "coverage", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--rays", type=Path)
    ap.add_argument("--variant", choices=["rf1", "rf2"], default="rf1")
    run(**vars(ap.parse_args()))
