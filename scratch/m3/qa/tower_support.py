"""Trace projected building support through training depths, fusion and mesh.

Counts refer to measured top-view cells, not filled silhouettes. Retain
every original candidate regardless of the cloud cross-check outcome.
"""

from pathlib import Path
import argparse
import numpy as np
from scratch.m3.qa import nearer_surface as ns, cloud_owners as links
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest

ct = ns.ct


def observe(root, ws, inputs, g, t, take):
    import building_instances as bi

    manifest = root / "bound/mesh_manifest.json"
    names, poses, mat, records = ct.dc.frozen(ws, inputs, manifest)
    v, f, meta, real = bi.load_mesh_entry(manifest, "A")
    if digest(Path(meta["path"])) != load_json(root / "terrain/survey.json")["binding"][
        "mesh"
    ] or not np.array_equal(real, mat):
        raise ValueError("wrong transform or geometry")
    idx = np.flatnonzero(take)
    pos = np.c_[ct.terrain_grid.xy_of(idx, g), t["top"][take]]
    if np.any(~np.isfinite(pos)):
        raise ValueError("missing surface")
    faces = t["face"][take]
    rt = ct.geometry.scene(v, f)
    counts = np.zeros((len(pos), 8), "u4")
    entry = np.zeros((len(pos), 3), "u4")
    used = 0
    for j, name in enumerate(names, 1):
        pose = poses[name]
        uv, ok, z = ct.view_support.project(pos, mat, pose)
        entry[:, 0] += ok
        if not ok.any():
            continue
        d, n = ct.dc.maps(ws, name, pose, records[name])
        used += 1
        at, delta = ct.ranges(uv, z, ok, pose[2], d, n)
        del d, n
        if not len(at):
            continue
        camera = mat[:3, :3] @ (-pose[0].T @ pose[1]) + mat[:3, 3]
        gap, hit = ns.cast(rt, camera, pos[at])
        kind = ns.classify(delta, gap, 1.0)
        counts[at] += kind
        entry[at, 1] += 1
        entry[at, 2] += kind[:, 6] & (hit == faces[at])
        if j % 100 == 0:
            print("views", j, flush=True)
    if (
        (entry[:, 0] < entry[:, 1]).any()
        or (entry[:, 2] > counts[:, 6]).any()
        or not np.array_equal(counts[:, [0, 5, 7]].sum(1), entry[:, 1])
    ):
        raise ValueError("omitted depth observations")
    return (
        counts,
        entry,
        dict(
            frames=len(names),
            relevant=used,
            receipt=digest(ws / "inventory.csv"),
            mode="train",
        ),
    )


def check_subset(take, source, cnt, e):
    with np.load(source / "samples.npz", allow_pickle=False) as z:
        rev = z["take"]
        a = rev[take]
        b = take[rev]
        if (
            a.sum() != b.sum()
            or not a.any()
            or not np.array_equal(cnt[a][:, [0, 5, 7]], z["ranges"][1][b])
            or not np.array_equal(e[a, 0], z["inside"][b])
            or not np.array_equal(e[a, 1], z["measured"][b])
        ):
            raise ValueError("earlier sample drift")
    return int(a.sum())


def group(dist, ev, cnt, entry):
    n = len(dist)
    if (
        ev.shape != (n,)
        or cnt.shape != (n, 8)
        or entry.shape != (n, 3)
        or np.any(dist < 0)
        or not np.isfinite(dist).all()
        or not np.isin(ev, [1, 2]).all()
        or (cnt[:, 6] < entry[:, 2]).any()
        or (entry[:, 0] < entry[:, 1]).any()
        or not np.array_equal(entry[:, 1], cnt[:, [0, 5, 7]].sum(1))
    ):
        raise ValueError("missing evidence")
    near = dist <= 2
    several = cnt[:, 6] >= 3
    direct = entry[:, 2] >= 3
    cuts = [0.25, 0.5, 1.0, 2.0]
    band = np.bincount(
        np.searchsorted(cuts, dist, side="left"), minlength=len(cuts) + 1
    )
    return dict(
        cells=n,
        observed=int((ev == 1).sum()),
        dist_bins=band.tolist(),
        within_two=int(near.sum()),
        depth_three=int(several.sum()),
        same_face_three=int(direct.sum()),
        have_both=int((near & several).sum()),
        neither=int((~near & ~several).sum()),
        none=int((cnt[:, 6] == 0).sum()),
        no_measurement=int((entry[:, 1] == 0).sum()),
        nearer_majority=int(((entry[:, 1] >= 3) & (cnt[:, 0] * 2 > entry[:, 1])).sum()),
    )


def categories(tower, relief, shape, cut, owner):
    if tower.shape != shape.shape or relief.shape != shape.shape or (shape < 0).any():
        raise ValueError("invalid contour")
    inside = shape == owner if owner is not None else np.zeros(shape.shape, bool)
    high = np.isfinite(relief) & (relief > cut)
    if (inside & ~high).any():
        raise ValueError("not a high sample")
    return dict(
        all=tower,
        overlap=tower & inside,
        unmatched=tower & ~inside,
        other_high=tower & high & ~inside,
        low=tower & np.isfinite(relief) & ~high,
        empty=tower & ~np.isfinite(relief),
    )


def run(root, ws, inputs, coverage, source, nearest, folder, owners, out):
    if out.exists():
        raise FileExistsError(out)
    report = load_json(owners)
    product = digest(root / "product/manifest.json")
    data, g, t, reg, _, ev = links.ck.zs.verify(root, coverage)
    cloud = load_json(folder / "components.json")
    study = load_json(source / "trace.json")
    spans = load_json(nearest / "distances.json")
    previous = cloud["trace"]
    if (
        report["inputs"]["product"] != product
        or report["inputs"]["cloud"] != digest(folder / "components.json")
        or report["code"] != digest(Path(links.__file__))
        or report["cloud"] != cloud
        or cloud["product"] != product
        or cloud["code"] != digest(Path(links.cs.__file__))
        or cloud["sha256"] != digest(folder / "components_private.npz")
        or previous != digest(source / "trace.json")
        or study["sha256"] != digest(source / "samples.npz")
        or study["config"]["range_differences_m"][1] != 1
        or spans["trace"] != previous
        or spans["bindings"] != cloud["bindings"]
        or spans["code"] != digest(Path(links.cs.ss.__file__))
        or spans["sha256"] != digest(nearest / "distances.npy")
    ):
        raise ValueError("foreign inputs")
    cat = load_json(root / "bodies/catalog.json")
    if data["inputs"]["bodies/catalog.json"] != digest(
        root / "bodies/catalog.json"
    ) or cat["sha256"] != digest(root / "bodies/cores.npz"):
        raise ValueError("changed ownership")
    with (
        np.load(root / "bodies/cores.npz") as c,
        np.load(root / "product/faces.npz") as z,
    ):
        idx = c["candidate"]
        links.ck.membership(
            cat["candidates"], z["label_id"], idx, z["building_instance_id"]
        )
    take = ((reg & 1) > 0) & (t["face"] >= 0) & (idx[t["face"]] > 0)
    who = idx[t["face"][take]]
    dist = np.load(nearest / "distances.npy", allow_pickle=False)[take]
    key = "level2_4"
    with np.load(folder / "components_private.npz") as z:
        section = z[key][take]
        relief = z["relief"][take]
    gate = cloud["layers"][key]["height_m"]
    print("checking all projected cells", len(dist), flush=True)
    cnt, entry, info = observe(root, ws, inputs, g, t, take)
    common = check_subset(take, source, cnt, entry)
    rows = []
    cell = g["step"] ** 2
    ev = ev[take]
    for i, p in enumerate(report["layers"][key]["candidates"], 1):
        parts = categories(who == i, relief, section, gate, p["cluster"])
        rec = {k: group(dist[v], ev[v], cnt[v], entry[v]) for k, v in parts.items()}
        if (
            i != p["core"]
            or not rec["all"]["cells"] * cell == p["top_m2"]
            or rec["overlap"]["cells"] * cell != p["intersection_m2"]
            or sum(rec[k]["cells"] for k in ("empty", "other_high", "low"))
            != rec["unmatched"]["cells"]
        ):
            raise ValueError("unaccounted area")
        rows.append(dict(core=i, **rec))
    total = group(dist, ev, cnt, entry)
    if sum(r["all"]["cells"] for r in rows) != total["cells"]:
        raise ValueError("lost group")
    out.mkdir(parents=True)
    raw = out / "rays_private.npz"
    np.savez_compressed(
        raw, flat=np.flatnonzero(take), measurements=entry, counts=cnt, owner=who
    )
    print("anchors from earlier trace", common, "/ current", total["cells"])
    publish(
        out / "report.json",
        dict(
            rows=rows,
            total=total,
            original=product,
            owners=digest(owners),
            cloud=digest(folder / "components.json"),
            source=previous,
            distances=digest(nearest / "distances.json"),
            ray_receipt=info,
            code=digest(Path(__file__)),
            private=digest(raw),
            compared=common,
            cell_m2=cell,
            layer=key,
            cut=gate,
            thresholds_m=[0.25, 0.5, 1.0, 2.0],
            split="train",
            note="All top hits assigned to any original roof candidate. For each non-overlap with the largest coincident high component, distinguish another high sample, lower cloud samples or no sample in the same column. Depth_three requires at least three reference frames with measured range AND first mesh hit within 1 m of the target, same_face_three additionally requires the identical source triangle. Distances are to retained 3D points in any column. No changes to class, ownership or geometry.",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "root",
        "ws",
        "inputs",
        "coverage",
        "source",
        "nearest",
        "folder",
        "owners",
        "out",
    ):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
