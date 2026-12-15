"""Independently replay a guarded Blender operation and review held-out views.

Level 1: reject structural errors. Level 2: protect every measured projection.
Level 3: retain a topology benefit only, returning the original for no-ops.
No changes are written to the master. The decision file points to one of
two read-back snapshots, not to an object shown over the master twice.
"""

import argparse
from pathlib import Path
import numpy as np
import cv2
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scratch.m3.photo_surface import project
from scratch.m3.refine import geometry
from scratch.m3.refine.terrain_grid import load_survey, locations
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest
from scratch.m4 import holdout, evaluation
from scratch.m4.building import kit_ops, survey


def decision(reasons, samples, max_px, closed, limit=1.5):
    if reasons:
        return dict(level=1, result="rollback", use="checkpoint", reasons=list(reasons))
    if samples <= 0 or not np.isfinite(max_px) or max_px < 0 or max_px > limit:
        return dict(
            level=2,
            result="rollback",
            use="checkpoint",
            reasons=["no_reliable_check" if samples <= 0 else "projection_loss"],
        )
    if closed <= 0:
        return dict(
            level=3, result="unchanged", use="checkpoint", reasons=["no_topology_gain"]
        )
    return dict(level=3, result="accept", use="candidate", reasons=[])


def support(z, g, terrain):
    v, f, body = z["v"], z["f"], z["body"].astype(bool)
    tri = f[body]
    u, w = tri.ravel(), np.roll(tri, 1, axis=1).ravel()
    graph = coo_matrix((np.ones(len(u)), (u, w)), shape=(len(v), len(v)))
    _, cc = connected_components(graph, directed=False)
    part = cc[f[:, 0]]
    votes = np.bincount(part[body])
    main = body & (part == votes.argmax())
    pts = v[f].mean(1)
    y, x, ok = locations(pts[:, :2], g)
    dz = np.where(ok, pts[:, 2] - terrain[y, x], np.nan)
    near = np.isfinite(dz) & (np.abs(dz) <= g["step"])
    obs = near & (~body) & (z["evidence"] == 1) & np.isin(z["label"], [2, 4, 5])

    def keys(index):
        it = f[index].astype(np.int64)
        adj = np.roll(it, -1, axis=1)
        return np.minimum(it, adj) * len(v) + np.maximum(it, adj)

    shared = np.intersect1d(keys(main & near), keys(obs))
    return dict(
        main_faces=int(main.sum()),
        satellite_faces=int(body.sum() - main.sum()),
        groups=int((votes > 0).sum()),
        main_contact_edges=len(shared),
        main_touch_faces=int((near & main).sum()),
        linked_min_height_m=float(np.nanmin(dz[main]))
        if np.isfinite(dz[main]).any()
        else None,
    )


def inspect(src, z, mapping, mat, target, ground):
    """Recheck original public IDs, corners, contact, face orientation and metadata."""
    issues = []
    v, f = z["v"], z["f"]
    if (
        f.shape != src["f"].shape
        or v.ndim != 2
        or v.shape[1] != 3
        or f.dtype.kind not in "iu"
        or f.min() < 0
        or f.max() >= len(v)
        or not np.isfinite(v).all()
        or len(np.unique(f)) != len(v)
        or len(z["vid"]) != len(v)
        or len(np.unique(z["vid"])) != len(v)
    ):
        return ["illegal_geometry"], {}
    if any(
        not np.array_equal(src[k], z[k])
        for k in ("fid", "body", "facade", "evidence", "label")
    ):
        return ["face_metadata"], {}
    if not np.array_equal(
        z["vid"][f], src["vid"][mapping[src["f"]]]
    ) or not np.array_equal(
        z["material_index"], src["body"].astype(int) * (1 + src["facade"].astype(int))
    ):
        issues.append("unapproved_mapping_or_owner")
    if (
        mat["material"] != target["material"]
        or not 0 < mat["thickness_m"] < np.inf
        or mat["thickness_m"] != target["thickness_m"]
    ):
        issues.append("material_or_thickness")
    if ground["main_contact_edges"] <= 0 or ground["main_touch_faces"] <= 0:
        issues.append("suspended_main_body")
    xyz = v[f].astype(float)
    orig = src["v"][src["f"]]
    offsets = np.linalg.norm(xyz - orig, axis=2)
    if np.any(offsets != 0):
        issues.append("changed_triangle")
    n = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    norm = np.linalg.norm(n, axis=1)
    n /= np.maximum(norm[:, None], 1.0e-24)
    # Match the Blender triangle kernel (its origin is vertex 1, not 0).
    # Sliver faces amplify roundoff under a cyclic permutation. Independently
    # test orientation in float64 and require read-back normals to match exactly.
    a = orig.astype("f")
    ref = np.cross(a[:, 2] - a[:, 1], a[:, 0] - a[:, 1])
    ref /= np.maximum(np.linalg.norm(ref, axis=1, keepdims=True), 1.0e-24)
    dot = np.einsum("ij,ij->i", n, z["normal"])
    if (
        (norm <= 0).any()
        or not np.isfinite(dot).all()
        or not np.allclose(dot, 1.0, atol=1.0e-5, rtol=0)
        or not np.array_equal(ref, z["normal"])
    ):
        issues.append("normal_or_area")
    topo, _ = survey.edges(f, src["body"])
    if topo["nonmanifold"] or topo["winding"]:
        issues.append("nonmanifold_or_orientation")
    return issues, dict(
        vertices=len(v),
        corners=f.size,
        triangles=len(f),
        moved_corners=int(np.count_nonzero(offsets)),
        max_displacement_m=float(offsets.max()),
        min_normal_dot=float(dot.min()) if np.isfinite(dot).all() else None,
        edges=topo,
        ground=ground,
    )


def check_files(root, folder, trial, src, b, record):
    triallog = load_json(trial / "trial.json")
    scene = load_json(root / "rf2/scene.json")
    if (
        triallog["survey"] != digest(folder / "survey.json")
        or triallog["rf"] != digest(root / "rf2/scene.json")
        or triallog["code"] != digest(Path(kit_ops.__file__))
        or scene["binding"] != b.binding
    ):
        raise ValueError("changed Blender context")
    mat = {
        scene["scenarios"]["baseline"]["objects"][k]["material"]
        for k in ("building", "facade")
    }
    (label,) = mat
    target = dict(
        material=label, thickness_m=scene["spec"]["materials"][label]["thickness_m"]
    )
    g, t = load_survey(root / "terrain", b)
    mapping, first, last, changes = survey.seam_plan(src["v"], src["f"], src["body"])
    if (
        not np.array_equal(src["mapping"], mapping)
        or first != record["before"]
        or last != record["after"]
        or record["changes"] != changes
    ):
        raise ValueError("unreproducible weld")
    checks = {}
    bad = []
    stages = {}
    for key, op in [("checkpoint", "identity"), ("candidate", "index_weld")]:
        meta = triallog["steps"][key]
        path = trial / (key + ".npz")
        if (
            digest(path) != meta["arrays"]
            or digest(trial / (key + ".blend")) != meta["blend"]
            or meta["operation"] != op
            or meta["source"] != record["source"]
        ):
            raise ValueError("untrusted snapshot")
        with np.load(path) as pack:
            z = dict(pack)
        stages[key] = z
        take = key == "candidate"
        hint = mapping if take else np.arange(len(mapping))
        # Invalid topology is a hard error before any geometric lookup.
        if (
            z["f"].shape != src["f"].shape
            or z["f"].min() < 0
            or z["f"].max() >= len(z["v"])
            or not np.array_equal(z["body"], src["body"])
            or not np.isfinite(z["v"]).all()
        ):
            fail = ["unsafe_topology"]
            val = {}
        else:
            fail, val = inspect(src, z, hint, meta, target, support(z, g, t["terrain"]))
        if val.get("edges") != (last if take else first):
            fail.append("unexpected_edges")
        checks[key] = val
        if fail and not take:
            raise ValueError("initial checkpoint failed " + str(fail))
        bad.extend(fail)
    if not np.array_equal(
        stages["checkpoint"]["normal"], stages["candidate"]["normal"]
    ):
        bad.append("normal_changed")
    if not bad:
        old, new = (checks[k]["ground"] for k in ("checkpoint", "candidate"))
        if (
            new["main_contact_edges"] < old["main_contact_edges"]
            or new["groups"] > old["groups"]
            or last["open"] > first["open"]
        ):
            bad.append("new_opening_or_loss_of_support")
    return stages, checks, bad


def centres(src, z, sel):
    return (
        src["fid"][sel],
        src["v"][src["f"][sel]].astype(float).mean(1),
        z["v"][z["f"][sel]].astype(float).mean(1),
    )


def in_view(cam, rt, indices, orig, candidate):
    uv, inside = project(orig, cam)
    ids = np.flatnonzero(inside)
    if not len(ids):
        return ids, 0.0
    rays = np.c_[np.broadcast_to(cam[2], (len(ids), 3)), orig[ids] - cam[2]]
    hit, _ = holdout.cast(rt, rays.astype("f"))
    visible = ids[hit == indices[ids]]
    if not len(visible):
        return visible, 0.0
    out, good = project(candidate[visible], cam)
    if not good.all():
        return visible, np.inf
    return visible, float(np.linalg.norm(uv[visible] - out, axis=1).max())


def overlay(item, rt, src, out, key):
    cam = item[0]
    down = 2
    photo = evaluation.photo(item, down)
    uv, good = project(src["v"].astype(float), cam)
    xy = uv[good] / down
    x0, y0 = np.maximum(0, np.floor(xy.min(0) - 20)).astype(int)
    x1, y1 = np.minimum(photo.shape[:2][::-1], np.ceil(xy.max(0) + 20)).astype(int)
    w, h = x1 - x0, y1 - y0
    size = min(1.0, 880.0 / max(w, h))
    w0, h0 = max(1, round(w * size)), max(1, round(h * size))
    raw = cv2.resize(photo[y0:y1, x0:x1], (w0, h0), interpolation=cv2.INTER_AREA)
    pix = np.indices((h0, w0))[::-1].reshape(2, -1).T
    pos = (pix + 0.5) * np.array([w / w0, h / h0]) + np.array([x0, y0]) - 0.5
    ids, _ = holdout.cast(rt, holdout.rays_for(pos, photo.shape[:2], cam))
    ids = ids.reshape(h0, w0)
    mask = np.isin(ids, src["fid"][src["body"]])
    boundary = (
        cv2.morphologyEx(mask.astype("u1"), cv2.MORPH_GRADIENT, np.ones((3, 3), "u1"))
        > 0
    )
    overlay = raw.copy()
    overlay[boundary] = [30, 214, 255]
    if key is not None:
        detail = np.isin(ids, src["fid"][key]) & mask
        overlay[detail] = (0.42 * raw[detail] + 0.58 * np.array([220, 225, 40])).astype(
            "u1"
        )
    plate = np.hstack([raw, overlay])
    if not cv2.imwrite(str(out), plate):
        raise IOError(out)
    return dict(
        gi=cam[0], rendered_pixels=int(mask.sum()), file=out.name, sha256=digest(out)
    )


def assess(b, src, candidate, items, out):
    rt = geometry.scene(b.v, b.f)
    sel = src["body"] & (src["evidence"] == 1)
    fid, source, edit = centres(src, candidate, sel)
    seen = np.zeros(len(source), int)
    slots = []
    drops = np.flatnonzero(src["mapping"] != np.arange(len(src["v"])))
    local = np.isin(src["f"][sel], np.union1d(drops, src["mapping"][drops])).any(1)
    worst = 0.0
    for gi, (cam, *_) in items.items():
        ix, change = in_view(cam, rt, fid, source, edit)
        if len(ix):
            seen[ix] += 1
            worst = max(worst, change)
            slots.append(
                dict(
                    gi=gi,
                    visible_faces=len(ix),
                    affected=int(local[ix].sum()),
                    max_px=change if np.isfinite(change) else None,
                )
            )
    photos = []
    for d in sorted(
        slots, key=lambda x: (-x["affected"], -x["visible_faces"], x["gi"])
    )[:3]:
        gi = d["gi"]
        photos.append(overlay(items[gi], rt, src, out / f"registered_{gi}.jpg", None))
    return dict(
        views=slots,
        reliable_faces=len(source),
        unique_visible=int((seen > 0).sum()),
        visible_pairs=int(seen.sum()),
        affected_reliable_faces=int(local.sum()),
        affected_visible=int((local & (seen > 0)).sum()),
        affected_pairs=int(seen[local].sum()),
        max_shift_px=worst if np.isfinite(worst) else None,
        plates=photos,
    )


def run(
    root, folder, trial, frozen, selection, views, out, split, lock=None, expected=None
):
    holdout.require_bound(
        lock,
        expected,
        [
            root / "product/manifest.json",
            folder / "survey.json",
            trial / "trial.json",
            Path(__file__),
        ],
    )
    b, _ = holdout.load_scene(root)
    data, src = survey.load(root, folder, b)
    items = evaluation.load(frozen, selection, views, split, lock, expected)
    stages, checks, bad = check_files(root, folder, trial, src, b, data)
    out.mkdir(exist_ok=False, parents=True)
    report = {} if bad else assess(b, src, stages["candidate"], items, out)
    closed = data["before"]["open"] - data["after"]["open"]
    val = report.get("max_shift_px")
    gate = decision(
        bad, report.get("visible_pairs", 0), np.inf if val is None else val, closed
    )
    name = gate["use"]
    selected = trial / (name + ".blend")
    receipt = dict(
        survey=digest(folder / "survey.json"),
        trial=digest(trial / "trial.json"),
        code=digest(Path(__file__)),
        split=split,
        lock=expected,
        views=digest(views / "views.json"),
        snapshots=checks,
        heldout=report,
        decision=gate,
        retained=selected.name,
        sha256=digest(selected),
        tolerance_px=1.5,
        note="First-hit observed triangle centroids. Pixel displacement is relative to the original, not error against surveyed truth. A zero shift follows for a pure index weld. Unseen defects stay unresolved. Contact is tested on the largest connected component.",
    )
    publish(out / "review.json", receipt)
    print(
        gate,
        "retained",
        selected.name,
        report.get("visible_pairs"),
        "pairs",
        report.get("affected_pairs"),
        "affected",
        val,
        "px",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "folder", "trial"):
        p.add_argument(k, type=Path)
    evaluation.arguments(p)
    run(**vars(p.parse_args()))
