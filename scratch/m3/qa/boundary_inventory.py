"""Count each visible roof candidate once across the original core boundary.

This is a first-hit index audit, not an independent field census. Adjacent
building cells may represent different elevations. Do not fill, merge or
delete any cells. All 3-D face indices and XY coordinates remain private.
"""

import argparse
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from scratch.m3.qa import core_checkpoints as ck
from scratch.m3.train_workspace import digest
from scratch.m3.rf.solve import load_json, publish


def dedup(a, b, total):
    x, y, z = map(lambda vals: set(vals) - {0}, (a, b, total))
    if x | y != z:
        raise ValueError("unexplained inventory")
    return dict(EC=len(x), outside=len(y), both=sorted(map(int, x & y)), E=len(z))


def seams(zone, cand, face):
    """Each pair of cells sharing a side is tested once, never a corner."""
    if (
        zone.ndim != 2
        or zone.shape != cand.shape
        or face.shape != cand.shape
        or np.any((cand > 0) & (face < 0))
    ):
        raise ValueError("bad footprint")
    result = {}
    for axis in (0, 1):
        a, b, c = [v.swapaxes(0, axis) for v in (zone, cand, face)]
        cross = (((a[1:] & 3) == 3) & ((a[:-1] & 3) == 1)) | (
            ((a[:-1] & 3) == 3) & ((a[1:] & 3) == 1)
        )
        use = cross & (b[1:] > 0) & (b[1:] == b[:-1])
        for key in np.unique(b[1:][use]):
            take = use & (b[1:] == key)
            counts = result.setdefault(int(key), [0, 0])
            counts[0] += int(take.sum())
            counts[1] += int((take & (c[1:] == c[:-1])).sum())
    return result


def partition(cand, owner, lab, ev, reg, step):
    if (
        not np.isfinite(step)
        or step <= 0
        or cand.ndim != 2
        or any(v.shape != cand.shape for v in (owner, lab, ev, reg))
        or np.any((cand > 0) & (lab != 1))
        or np.any((owner > 0) & (cand == 0))
        or np.any((lab == 1) & ~np.isin(ev, [1, 2]))
    ):
        raise ValueError("invalid grid membership")
    counts = {}
    saved = {}
    for name in ("EC", "outside", "E"):
        mask = (lab == 1) & np.isin(reg, ck.zs.REGIONS[name])
        orphan = mask & (cand == 0)
        cat = np.select([owner > 0, cand > 0], [1, 2], default=3)
        mat = np.bincount((cat[mask] * 3 + ev[mask]).astype(int), minlength=12).reshape(
            4, 3
        )
        if int(mat[1:, 1:].sum()) != int(mask.sum()):
            raise ValueError("incomplete strata")
        groups, n = ndi.label(orphan)
        part = np.bincount(groups.ravel())[1:]
        saved[name] = (np.unique(cand[mask]), np.unique(owner[mask]))
        counts[name] = dict(
            area=float(mask.sum() * step**2),
            strata_m2=(mat[1:, 1:] * step**2).tolist(),
            unseeded_parts=int(n),
            max_unseeded_m2=float(part.max(initial=0) * step**2),
        )
    if not np.allclose(
        np.add(counts["EC"]["strata_m2"], counts["outside"]["strata_m2"]),
        counts["E"]["strata_m2"],
        atol=1e-7,
        rtol=0,
    ):
        raise ValueError("unbalanced footprints")
    return counts, [dedup(*it) for it in zip(*saved.values(), strict=True)]


def connected_sides(tri, left, right):
    """Test actual paths through shared source edges, without welding vertices."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if (
        tri.ndim != 2
        or tri.shape[1] != 3
        or not len(tri)
        or tri.dtype.kind not in "iu"
        or np.any(tri < 0)
        or tri.max() >= 2**32
        or any(
            p.ndim != 1
            or p.dtype.kind not in "iu"
            or not p.size
            or p.min() < 0
            or p.max() >= len(tri)
            for p in (left, right)
        )
    ):
        raise ValueError("bad source topology")
    v = tri.astype("u8")
    w = np.roll(v, -1, axis=1)
    if (v == w).any():
        raise ValueError("repeated vertex")
    codes = ((np.minimum(v, w) << 32) | np.maximum(v, w)).ravel()
    p = np.argsort(codes)
    same = codes[p[1:]] == codes[p[:-1]]
    i, j = p[:-1][same] // 3, p[1:][same] // 3
    adj = coo_matrix((np.ones(len(i), np.uint8), (i, j)), shape=(len(tri), len(tri)))
    count, labels = connected_components(adj, directed=False)
    cross = np.intersect1d(labels[left], labels[right])
    selected = np.isin(labels, cross)
    return dict(
        components=int(count),
        bridging=len(cross),
        faces=int(selected.sum()),
        total_faces=len(tri),
        core_cells_on_connected=int(selected[left].sum()),
        outer_cells_on_connected=int(selected[right].sum()),
    )


def census(root, coverage, plan, reference, other, out):
    if out.exists():
        raise FileExistsError(out)
    doc, g, t, reg, lab, ev = ck.zs.verify(root, coverage)
    product = digest(root / "product/manifest.json")
    cat = load_json(root / "bodies/catalog.json")
    alt = load_json(other / "catalog.json")
    before = load_json(reference)
    config = load_json(plan)
    ck.check_plan(config)
    if (
        doc["inputs"]["bodies/catalog.json"] != digest(root / "bodies/catalog.json")
        or any(
            c["binding"] != doc["binding"]
            or c["region"] != doc["coverage"]
            or c["sha256"] != digest(folder / "cores.npz")
            for c, folder in ((cat, root / "bodies"), (alt, other))
        )
        or before["plan"] != digest(plan)
        or before["report"]["product"] != product
        or before["code"] != digest(Path(ck.__file__))
    ):
        raise ValueError("unbound inventory")
    with (
        np.load(root / "product/faces.npz") as p,
        np.load(root / "bodies/cores.npz") as c,
        np.load(other / "cores.npz") as b,
    ):
        idx, inst = c["candidate"], p["building_instance_id"]
        if not np.array_equal(idx, b["candidate"]):
            raise ValueError("candidate IDs differ")
        for inventory in (cat, alt):
            ck.membership(inventory["candidates"], p["label_id"], idx, inst)
    face = t["face"]
    cand = np.where(face < 0, 0, idx[face])
    owner = np.where(face < 0, 0, inst[face])
    checks = ck.sample(
        config,
        g,
        dict(
            candidate=cand,
            object=owner,
            top=t["top"],
            label=lab,
            evidence=ev,
            region=reg,
        ),
    )
    if checks != before["report"]["probes"]:
        raise ValueError("frozen probe drift")
    refs = [
        {
            k: v[k]
            for k in ("key", "role", "index", "zone", "candidate", "object", "class_id")
        }
        for v in checks
    ]
    counts, (groups, objects) = partition(cand, owner, lab, ev, reg, g["step"])
    cross = seams(reg, cand, face)
    area = {}
    for key in ("EC", "outside", "E"):
        use = np.isin(reg, ck.zs.REGIONS[key]) & (lab == 1)
        area[key] = (
            np.bincount(cand[use], minlength=len(cat["candidates"]) + 1)
            * g["step"] ** 2
        )
        if (
            counts[key]["area"] != doc["sky_m2"][key]["classes"][1]
            or area[key].sum() != counts[key]["area"]
        ):
            raise ValueError("building area not conserved")
    if not np.array_equal(area["EC"] + area["outside"], area["E"]):
        raise ValueError("candidate area drift")
    from scratch.m3.qa.scene_bundle import read

    raw = read(root / "bound/mesh_manifest.json", root / "semantic")
    if raw.binding != doc["binding"]:
        raise ValueError("source changed")
    rows = []
    for r in cat["candidates"]:
        i = r["core"]
        ec = (reg & 3) == 3
        outside = (reg & 3) == 1
        a, b = (face[(cand == i) & m] for m in [ec, outside])
        shared = np.intersect1d(a, b)
        edges, same = cross.get(i, (0, 0))
        if (edges or len(shared)) and i not in groups["both"]:
            raise ValueError("cross-border mismatch")
        topology = None
        if i in groups["both"]:
            ids = np.flatnonzero(idx == i)
            side = [np.searchsorted(ids, cells) for cells in (a, b)]
            if not all(
                np.array_equal(ids[k], z) for k, z in zip(side, (a, b), strict=True)
            ):
                raise ValueError("wrong face owner")
            topology = connected_sides(raw.f[ids], *side)
        rows.append(
            dict(
                topology=topology,
                candidate=i,
                official=r["building"],
                top_m2={k: float(arr[i]) for k, arr in area.items()},
                pairs=edges,
                same_face_pairs=same,
                shared_faces=len(shared),
                controls=[w["index"] for w in refs if w["candidate"] == i],
            )
        )
    report = dict(
        product=product,
        code=digest(Path(__file__)),
        catalog=digest(root / "bodies/catalog.json"),
        second_catalog=digest(other / "catalog.json"),
        source=digest(reference),
        step=g["step"],
        axes=[
            ["assigned", "candidate_rejected", "no_candidate"],
            ["observed", "inferred"],
        ],
        areas=counts,
        candidates=groups,
        official=objects,
        profiles=rows,
        controls=refs,
        note="Top visible building class only. Adjacent pairs share a grid edge across EC and outside. Shared source faces are unique and not counted as separate buildings. 4-neighbor components are cut by reporting masks and not necessarily continuous in 3-D. Does not establish an independent inventory.",
    )
    publish(out, report)
    print(groups, objects, counts, flush=True)
    print([r for r in rows if r["candidate"] in groups["both"]])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in "root coverage plan reference other out".split():
        p.add_argument(k, type=Path)
    census(**vars(p.parse_args()))
