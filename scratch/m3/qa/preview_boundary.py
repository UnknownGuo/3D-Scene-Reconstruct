"""Conservative inspection LOD. Freeze open mesh edges; check visible gaps.

Only original vertices are pinned. No hole is triangulated, no triangles
are created independently of the source, and a support check may never add
a removed parent back. All fitting/checking here is geometry-only. The
unaltered full mesh is still the reference for any scientific analysis.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scratch.m3.qa import preview_lod, instance_scene as io

# Fractions of a reporting-grid cell. The last phase is diagnostic only.
SUBDIVISIONS = 4
PHASES = tuple(
    (x / SUBDIVISIONS, y / SUBDIVISIONS)
    for y in range(SUBDIVISIONS)
    for x in range(SUBDIVISIONS)
)
AUDIT = (1 / 3, -1 / 3)


def fingerprint(points, faces, attributes, ids):
    h = hashlib.sha256()
    for a in (points, faces, ids, *(attributes[k] for k in sorted(attributes))):
        h.update(str((a.shape, a.dtype.str)).encode("ascii"))
        h.update(np.ascontiguousarray(a).view("u1"))
    return h.hexdigest()


def open_edges(f, nv):
    """Freeze both endpoints of any edge not used exactly twice."""
    if (
        f.ndim != 2
        or f.shape[1] != 3
        or not len(f)
        or f.dtype.kind not in "iu"
        or f.min() < 0
        or f.max() >= nv
        or nv >= 2**32
    ):
        raise ValueError("invalid mesh")
    u = f.astype(np.uint64)
    v = np.roll(u, -1, axis=1)
    if np.any(u == v):
        raise ValueError("zero edge")
    code = ((np.minimum(u, v) << 32) | np.maximum(u, v)).ravel()
    del u, v
    code.sort()
    borders = np.flatnonzero(np.r_[True, code[1:] != code[:-1], True])
    single = code[borders[:-1][np.diff(borders) != 2]]
    fixed = np.zeros(nv, bool)
    fixed[single >> 32] = True
    fixed[single & 4294967295] = True
    return fixed


def protect(v, f):
    ends = open_edges(f, len(v))
    required = np.flatnonzero(np.any(ends[f], axis=1))
    fixed = ends.copy()
    fixed[f[required]] = True
    return fixed, required, int(ends.sum())


def check_pinned(v, f, required, preview):
    x, y, _, ids = preview
    a = np.searchsorted(ids, required)
    if (
        np.any(a >= len(ids))
        or not np.array_equal(ids[a], required)
        or not np.array_equal(x[y[a]], v[f[required]])
    ):
        raise ValueError("open-edge triangle changed")


def source(v, f, q, keep):
    if keep is None:
        return v, f, q, None
    if keep.dtype != bool or keep.shape != (len(f),) or not keep.any():
        raise ValueError("invalid subset")
    ix = np.flatnonzero(keep)
    use, inv = np.unique(f[ix].reshape(-1), return_inverse=True)
    return v[use], inv.reshape(-1, 3).astype("i4"), {k: z[ix] for k, z in q.items()}, ix


def restore(folder, manifest, subset, v, f, q, keep, limit):
    """Blender-side replay from a bound protection mask; no SciPy required."""
    path = folder / "audit.json"
    z = folder / "protected.npz"
    report = json.loads(path.read_text())
    if (
        report["manifest"] != manifest
        or report["subset"] != subset
        or report["selection"] != io.sha(z)
        or report["code"] != io.sha(Path(__file__))
        or report["algorithm"] != io.sha(Path(preview_lod.__file__))
        or report["final"]["triangles"] > limit
        or report["final"]["all_phases_different"] != 0
        or (keep is None) != (subset is None)
    ):
        raise ValueError("unbound boundary-preserving preview")
    x, y, a, local = source(v, f, q, keep)
    with np.load(z, allow_pickle=False) as control:
        fixed = control["fixed"]
    if (
        fixed.dtype != bool
        or fixed.shape != (len(x),)
        or fixed.sum() != report["pinned"]
    ):
        raise ValueError("invalid protected vertices")
    out = preview_lod.collapse(x, y, a, report["step_m"], fixed=fixed)
    if (
        len(out[1]) != report["final"]["triangles"]
        or fingerprint(*out) != report["signature"]
    ):
        raise ValueError("preview geometry or parent mismatch")
    u, w, attrs, ids = out
    return (
        report["step_m"],
        (u, w, attrs, ids if local is None else local[ids]),
    ), io.sha(path)


def counts(src, preview, labels, guess, selected):
    if (
        src.shape != preview.shape
        or selected.dtype != bool
        or src.shape != selected.shape
    ):
        raise ValueError("incompatible projection")
    a, b = src[selected], preview[selected]
    if a.min() < -1 or b.min() < -1 or a.max() >= len(labels) or b.max() >= len(guess):
        raise ValueError("foreign hit")
    i = np.where(a < 0, 8, labels[a])
    j = np.where(b < 0, 8, guess[b])
    bins = np.bincount(i.astype(int) * 9 + j, minlength=81).reshape(9, 9)
    return dict(
        cells=len(a),
        missing=int((a < 0).sum()),
        extra=int(bins[8, :8].sum()),
        lost=int(bins[:8, 8].sum()),
        visible_union=len(a) - int(bins[8, 8]),
        same_class=int(np.trace(bins[:8, :8])),
    )


def cells(rt, g, z, phases):
    from scratch.m3.refine import terrain_grid as tg, geometry

    results = []
    for p in phases:
        a = np.empty(g["nx"] * g["ny"], "i4")
        for i in range(0, len(a), 500000):
            end = min(i + 500000, len(a))
            xy = tg.xy_of(np.arange(i, end), g) + np.asarray(p) * g["step"]
            a[i:end] = geometry.topdown(rt, xy, z)[0]
        results.append(a.reshape(g["ny"], g["nx"]))
    return np.stack(results)


def summary(old, new, lab, alt, n, reg):
    masks = dict(
        grid=np.ones_like(reg, bool),
        E=(reg & 1) > 0,
        EC=(reg & 3) == 3,
        outside=(reg & 3) == 1,
    )
    info = {key: counts(old[0], new[0], lab, alt, s) for key, s in masks.items()}
    diff = (old < 0) != (new < 0)
    return dict(
        triangles=int(n),
        zones=info,
        phase_different=[int(x.sum()) for x in diff],
        all_phases_different=int(diff.sum()),
    )


def rim_halo(covered):
    """Preserve the visible perimeter and its one-cell orthogonal neighbors."""
    from scipy import ndimage as ndi

    if covered.ndim != 2 or covered.dtype != bool or not covered.any():
        raise ValueError("invalid coverage for silhouette")
    rim = ndi.binary_dilation(~covered) & covered
    return ndi.binary_dilation(rim)


def extend(fixed, faces, parent, old, new, xy_index, turn):
    """Protect displaced source triangles and nearby clusters, never add faces."""
    from scipy import ndimage as ndi

    mismatch = (old < 0) != (new < 0)
    before = int(fixed.sum())
    if mismatch.any():
        a = old[mismatch]
        b = new[mismatch]
        fixed[faces[a[a >= 0]]] = True
        fixed[faces[parent[b[b >= 0]]]] = True
        y, x = xy_index
        affected = ndi.distance_transform_edt(~mismatch.any(axis=0)) <= turn + 1
        fixed[affected[y, x]] = True
    return int(fixed.sum()) - before


def run(root, coverage, previous, out, review=None):
    from scratch.m3.qa import class_blend as flat, zone_summary as zs
    from scratch.m3.refine import terrain_grid as tg, geometry
    from scratch.m3.rf.solve import publish

    if out.exists():
        raise FileExistsError(out)
    v, f, q, manifest = io.load_product(root)
    flat.check_product(root, q, manifest)
    d, g, t, reg, lab, _ = zs.verify(root, coverage)
    prior = json.loads(previous.read_text())
    if (
        prior["manifest"] != manifest
        or prior["sha256"] != io.sha(previous.with_suffix(".blend"))
        or prior["palette"] != io.options()["semantic"]
    ):
        raise ValueError("different previous delivery")
    keep, meta = (
        flat.read_selection(review, manifest, len(f)) if review else (None, None)
    )
    if prior.get("subset") != meta:
        raise ValueError("different subset")
    x, y, a, ids = source(v, f, q, keep)
    step = prior["step_m"]
    z = float(v[:, 2].max() + 50)
    # Unaligned PLY header offsets expose NumPy's '=f' buffer format to Open3D.
    obj = geometry.scene(np.array(x, dtype=np.float32, order="C", copy=True), y)
    ref = cells(obj, g, z, PHASES)
    hold = cells(obj, g, z, [AUDIT])[0]
    del obj
    if review:
        with np.load(review / "subset.npz", allow_pickle=False) as r:
            lookup = r["first_face"]
    else:
        lookup = t["face"]
    if not np.array_equal(ref[0] < 0, lookup < 0):
        raise ValueError("first-hit mask disagrees with reporting surface")
    old = preview_lod.collapse(x, y, a, step)
    if len(old[1]) != prior["light"]["triangles"]:
        raise ValueError("baseline LOD changed")
    rt = geometry.scene(old[0], old[1])
    initial = summary(
        ref,
        cells(rt, g, z, PHASES),
        a["label_id"],
        old[2]["label_id"],
        len(old[1]),
        reg,
    )
    initial["independent"] = counts(
        hold,
        cells(rt, g, z, [AUDIT])[0],
        a["label_id"],
        old[2]["label_id"],
        np.ones_like(reg, bool),
    )
    del rt, old
    print("baseline", initial["zones"]["E"], flush=True)
    fixed, required, edges = protect(x, y)
    j, i, valid = tg.locations(x[:, :2], g)
    if not valid.all():
        raise ValueError("mesh beyond grid")
    fixed |= rim_halo(ref[0] >= 0)[j, i]
    history = []
    while True:
        preview = preview_lod.collapse(x, y, a, step, fixed=fixed)
        check_pinned(x, y, required, preview)
        u, w, attrs, parent = preview
        if len(w) > flat.LIMIT:
            raise ValueError("preview budget exceeded")
        rt = geometry.scene(u, w)
        new = cells(rt, g, z, PHASES)
        result = summary(ref, new, a["label_id"], attrs["label_id"], len(w), reg)
        history.append(
            dict(
                pinned=int(fixed.sum()),
                faces=len(w),
                differences=result["phase_different"],
            )
        )
        print(history[-1], flush=True)
        if result["all_phases_different"] == 0:
            break
        del rt
        if extend(fixed, y, parent, ref, new, (j, i), len(history) - 1) == 0:
            raise ValueError("no progress preserving voids")
    result["independent"] = counts(
        hold,
        cells(rt, g, z, [AUDIT])[0],
        a["label_id"],
        attrs["label_id"],
        np.ones_like(reg, bool),
    )
    out.mkdir()
    path = out / "protected.npz"
    np.savez_compressed(path, fixed=fixed)
    report = dict(
        manifest=manifest,
        grid_step=g["step"],
        coverage=d["coverage"],
        subset=meta,
        code=io.sha(Path(__file__)),
        algorithm=io.sha(Path(preview_lod.__file__)),
        selection=io.sha(path),
        signature=fingerprint(*preview),
        step_m=step,
        previous=io.sha(previous),
        edge_vertices=edges,
        unchanged_faces=len(required),
        pinned=int(fixed.sum()),
        initial=initial,
        history=history,
        final=result,
        phases=PHASES,
        independent_offset=AUDIT,
        note="Original triangles bordering mesh openings retained exactly. A one-cell halo protects the visible rim. Displaced source faces and nearby vertices are then locked until all 16 subcell phases agree. A separate shifted grid is diagnostic only. Not a continuous geometric guarantee or an independent classification test. Never substitute a reduced mesh in acceptance or ray tracing.",
    )
    publish(out / "audit.json", report)
    print(
        "final", result["zones"]["E"], "check shift", result["independent"], flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in "root coverage previous out".split():
        p.add_argument(k, type=Path)
    p.add_argument("--review", type=Path)
    run(**vars(p.parse_args()))
