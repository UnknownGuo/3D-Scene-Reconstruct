"""Generate an isolated original-face paving proposal, never new geometry.

Reuse previously frozen ground decisions where possible. On all other cells,
remove exemplars from the query's 35m block, its own face and within 12m.
Grid centres are a screening tool, never an estimate of changed surface.
Only propagate to entire triangles fully inside the accepted footprint.
"""

from pathlib import Path
import argparse
import numpy as np
from scratch.m3.qa import ground_checks as gc, whole_face_review as wf
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest

gl = gc.gl
gv = gc.gv


def excluded(xy, ids, targets, target_faces, cell, distance):
    if (
        min(cell, distance) <= 0
        or not np.isfinite([cell, distance]).all()
        or xy.shape != (len(ids), 2)
        or targets.shape != (len(target_faces), 2)
        or not np.isfinite(xy).all()
        or not np.isfinite(targets).all()
        or ids.ndim != 1
        or target_faces.ndim != 1
        or any(a.dtype.kind not in "iu" or (a < 0).any() for a in (ids, target_faces))
    ):
        raise ValueError("invalid spatial filter")
    x = np.floor(xy / cell)
    y = np.floor(targets / cell)
    same = (x[:, None, 0] == y[:, 0]) & (x[:, None, 1] == y[:, 1])
    near = (
        (xy[:, None, 0] - targets[:, 0]) ** 2 + (xy[:, None, 1] - targets[:, 1]) ** 2
    ) < distance**2
    return same | near | (ids[:, None] == target_faces)


def blockscores(vectors, points, faces, ref, positions, ref_faces, opt):
    if (
        len(ref[0]) != len(positions)
        or len(points) != len(vectors[0])
        or any(len(x) != len(points) for x in vectors)
    ):
        raise ValueError("reference length mismatch")
    mask = excluded(
        points,
        faces,
        positions,
        ref_faces,
        opt["split"]["salt_cell_m"],
        opt["exclusion_m"],
    )
    sets, lookup = np.unique(np.packbits(mask, axis=1), axis=0, return_inverse=True)
    lookup = lookup.ravel()
    result = [np.full(len(points), -1, int) for j in range(4)]
    for j, h in enumerate(sets):
        keep = ~np.unpackbits(h, count=len(positions)).astype(bool)
        sel = np.flatnonzero(lookup == j)
        if mask[np.ix_(sel, keep)].any():
            raise ValueError("same-block training support")
        pred = gv.compare_vectors(
            *(x[sel] for x in vectors), tuple(x[keep] for x in ref), opt
        )
        for target, a in zip(result, pred, strict=True):
            target[sel] = a
    if any((k < 0).any() for k in result):
        raise ValueError("unassigned query")
    return dict(
        zip(["central", "views", "support", "agreed"], result, strict=True)
    ), mask.sum(1)


def unanimous_sources(table, flat):
    """All grid centres landing on the same source face must be supported."""
    if (
        table.ndim != 2
        or table.dtype.kind != "i"
        or table.min() < -1
        or not len(flat)
        or flat.ndim != 1
        or flat.dtype.kind not in "iu"
        or flat.min() < 0
        or flat.max() >= table.size
        or (np.diff(flat.astype(np.int64)) <= 0).any()
        or (table.ravel()[flat] < 0).any()
    ):
        raise ValueError("malformed source selection")
    accepted = np.zeros(table.shape, bool)
    accepted.ravel()[flat] = True
    ids = np.unique(table[accepted])
    keep = np.setdiff1d(ids, table[~accepted])
    if not len(keep) or (np.isin(table, keep) & ~accepted).any():
        raise ValueError("invalid footprint")
    return keep


def predict(v, f, t, g, reg, lab, ctx, bound, r, ref, library, hold):
    rec, a = gc.training_data(hold)
    if rec["bound"] != bound or rec["camera_count"] != len(ctx[0]):
        raise ValueError("different held-out run")
    opt = r["options"]
    ok = gl.ground_mask(t, reg, opt["geometry"]) & (lab == 5)
    flat = np.flatnonzero(ok)
    xy = gl.terrain_grid.xy_of(flat, g)
    face = t["face"][ok]
    pts = np.c_[xy, t["top"][ok]]
    train = load_json(library / "train_private.json")["records"]
    select = gl.pp.split(xy, opt["split"]) & gl.st.available(
        xy, face, train, opt["exclusion_m"]
    )
    if (
        not np.array_equal(flat[select], a["flat"])
        or not np.array_equal(pts[select], a["pts"])
        or not np.array_equal(face[select], a["face"])
        or not np.array_equal(reg[ok][select] & 3, a["zone"])
    ):
        raise ValueError("changed held-out points")
    key = gv.decode(load_json(library / "blind_private.json")["labels"], len(train)) > 0
    pos = np.array([k["xyz"][:2] for k in train])[key]
    refs = np.array([k["face"] for k in train])[key]
    if len(refs) != len(ref[0]):
        raise ValueError("wrong library size")
    out = {
        k: np.full(len(flat), -1, int)
        for k in ("views", "central", "support", "agreed")
    }
    for k in out:
        out[k][select] = a[k]
    removed = np.zeros(len(flat), int)
    so = opt["sight"]
    rt = gl.cc.scene(v, f)
    todo = np.flatnonzero(~select)
    # Group nearby sites to bound the memory and the number of feature mounts.
    blocks = np.floor(xy[todo] / opt["split"]["salt_cell_m"])
    todo = todo[np.lexsort(blocks.T)]
    for start in range(0, len(todo), 20000):
        take = todo[start : start + 20000]
        xyz, ids = pts[take], face[take]
        normals = gc.sp.check_xyz(v[f[ids]].astype(float), xyz)
        views = gl.cc.sightlines(xyz, ids, normals, ctx[0], rt, so)
        vectors = gl.gather(views, *ctx, so["max_views"])
        scores, n = blockscores(vectors, xyz[:, :2], ids, ref, pos, refs, opt)
        for k in out:
            out[k][take] = scores[k]
        removed[take] = n
        print("screened", start + len(take), "of", len(todo), flush=True)
        del views, vectors
    if (
        any((v < 0).any() for v in out.values())
        or (out["support"] > out["views"]).any()
        or np.any((out["agreed"] == 2) & (out["views"] < so["min_views"]))
    ):
        raise ValueError("incomplete predictions")
    return dict(
        flat=flat,
        source_face=face,
        zone=reg[ok] & 3,
        reused=select,
        excluded=removed,
        **out,
    ), rt


def summarize(a):
    results = {}
    for name, mask in (
        ("E", a["zone"] > 0),
        ("EC", a["zone"] == 3),
        ("outside", a["zone"] == 1),
    ):
        chosen = mask & (a["agreed"] == 2)
        results[name] = dict(
            ground=int(mask.sum()),
            replayed=int((mask & a["reused"]).sum()),
            total_views=int(a["views"][mask].sum()),
            excluded_at_least_one=int((mask & (a["excluded"] > 0)).sum()),
            suggested=int(chosen.sum()),
            including_prior=int((chosen & a["reused"]).sum()),
            distribution=np.bincount(a["agreed"][mask], minlength=8).tolist(),
        )
    return results


def infer(root, coverage, selection, cache, config, src, evidence, hold, out):
    import cv2

    cv2.setNumThreads(1)
    if out.exists():
        raise FileExistsError(out)
    bound, r, ref = gc.bindings(src, config, evidence)
    if r["selection"] != digest(selection) or r["product"] != digest(
        root / "product/manifest.json"
    ):
        raise ValueError("unbound training data")
    meta, g, t, reg, lab, ev, v, f, ctx = gl.bind(root, coverage, selection, cache)
    arrays, rt = predict(v, f, t, g, reg, lab, ctx, bound, r, ref, src, hold)
    out.mkdir(parents=True)
    values = out / "screen_private.npz"
    np.savez_compressed(values, **arrays)
    record = dict(
        bound=bound,
        split="train",
        hold=digest(hold / "train.json"),
        code=digest(Path(__file__)),
        holdout_code=digest(Path(gc.__file__)),
        values=digest(values),
        grid=summarize(arrays),
        cell_m2=g["step"] ** 2,
    )
    publish(out / "screen.json", record)
    print("grid screened", record["grid"]["E"], flush=True)


def load_screen(out):
    doc = load_json(out / "screen.json")
    path = out / "screen_private.npz"
    if (
        doc["split"] != "train"
        or doc["values"] != digest(path)
        or doc["code"] != digest(Path(__file__))
        or doc["holdout_code"] != digest(Path(gc.__file__))
    ):
        raise ValueError("changed grid")
    with np.load(path) as z:
        data = dict(z)
    if summarize(data) != doc["grid"]:
        raise ValueError("bad counts")
    return doc, data


def surface(root, coverage, out):
    import building_instances as bi

    if (out / "summary.json").exists():
        raise FileExistsError(out)
    doc, a = load_screen(out)
    if doc["bound"]["product"] != digest(root / "product/manifest.json"):
        raise ValueError("foreign product")
    meta, g, t, reg, lab, ev = gl.cc.zone_summary.verify(root, coverage)
    v, f, e, _ = bi.load_mesh_entry(root / "bound/mesh_manifest.json", "A")
    if digest(Path(e["path"])) != meta["binding"]["mesh"]:
        raise ValueError("different mesh")
    rt = gl.cc.scene(v, f)
    sky = float(v[:, 2].max() + 50.0)
    relief, limits = wf.settings()
    cfg = gl.options(Path(gl.__file__).with_suffix(".json"))
    allowed = gl.ground_mask(t, reg, cfg["geometry"]) & (lab == 5)
    if (
        not np.array_equal(np.flatnonzero(allowed), a["flat"])
        or not np.array_equal(t["face"][allowed], a["source_face"])
        or not np.array_equal(reg[allowed] & 3, a["zone"])
        or doc["cell_m2"] != g["step"] ** 2
        or doc["bound"]["config"] != digest(Path(gl.__file__).with_suffix(".json"))
    ):
        raise ValueError("screen or settings no longer applicable")
    take = a["flat"][a["agreed"] == 2]
    eligible = unanimous_sources(t["face"], take)
    with np.load(root / "product/faces.npz") as z:
        label = z["label_id"]
        prior = z["evidence_type"]
        ids, steps = wf.select(
            "paving", 5, eligible, label, g, t, v, f, rt, sky, relief, limits
        )
        wf.ext.check_sources(z, ids, 5)
        changed = np.isin(t["face"], ids)
        if (
            not np.isin(np.flatnonzero(changed), take).all()
            or not allowed[changed].all()
            or steps["anchored"] != len(ids)
            or (np.diff(ids) <= 0).any()
        ):
            raise ValueError("expanded support")
        areas = wf.ext.measure(rt, sky, g, t, reg, v, f, ids)
        if any(m["visible"]["beyond"] > 0 for m in areas["levels"].values()):
            raise ValueError("outside effective area")
        patch = wf.save(out / "soil_to_paving.npz", ids, 5, prior[ids], 2)
        grouped = {}
        for key, mask in (
            ("E", (reg & 1) > 0),
            ("EC", (reg & 3) == 3),
            ("outside", (reg & 3) == 1),
        ):
            m = mask & changed
            if areas["centres"][key] != m.sum() * doc["cell_m2"]:
                raise ValueError("centre mismatch")
            grouped[key] = dict(
                changed_centres=int(m.sum()),
                prior_evidence=np.bincount(ev[m], minlength=3).tolist(),
                final_counts=np.bincount(
                    np.where(changed, 2, lab)[mask], minlength=9
                ).tolist(),
            )
    data = dict(
        **doc,
        screen=digest(out / "screen.json"),
        face_code=digest(Path(wf.__file__)),
        measure_code=digest(Path(wf.ext.__file__)),
        steps=steps,
        original=5,
        proposal=2,
        evidence=2,
        original_evidence=np.bincount(prior[ids], minlength=3).tolist(),
        mask=grouped,
        areas=areas,
        patch=patch,
        note="Separate diagnostic surface delta. Existing bare-soil triangles only. Every grid centre on an eligible seed face must agree. Every cell with positive projected overlap must support the change. All vertices must be near local ground, with visible centroid and edge path to a seed. All proposals are inferred. No mesh or product edits. No test views.",
    )
    publish(out / "summary.json", data)
    print("surface", steps, areas["levels"]["16"]["visible"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    for mode, args in (
        ("infer", "root coverage selection cache config src evidence hold out"),
        ("surface", "root coverage out"),
    ):
        a = sub.add_parser(mode)
        for k in args.split():
            a.add_argument(k, type=Path)
    kw = vars(p.parse_args())
    (infer if kw.pop("mode") == "infer" else surface)(**kw)
