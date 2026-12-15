"""Cross-tabulate observed high components against *all* roof candidates.

Use effective area as a single domain before counting either side of the
original boundary. All secondary links are diagnostics, not official IDs.
"""

from pathlib import Path
import argparse
import numpy as np
from scratch.m3.qa import cloud_segments as cs, core_checkpoints as ck, body_trial as bt
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest


def overlap(pixel, claim, areas, core_areas, n, cell, minimum, mask):
    m = len(areas)
    if (
        pixel.ndim != 2
        or claim.shape != pixel.shape
        or mask.shape != pixel.shape
        or mask.dtype != bool
        or any(a.dtype.kind not in "ui" or a.min() < 0 for a in (pixel, claim))
        or pixel.max() > m
        or claim.max() > n
        or n < 1
        or not 0 < cell <= minimum
        or len(core_areas) != m
    ):
        raise ValueError("invalid cloud tables")
    dim = (m + 1, n + 1)
    all_cells = np.bincount(
        (pixel.astype("i8") * (n + 1) + claim).ravel(), minlength=np.prod(dim)
    ).reshape(dim)
    grid = all_cells * cell
    size = grid[1:].sum(1)
    surface = grid[:, 1:].sum(0)
    if (
        (size < minimum).any()
        or not np.array_equal(size, np.array(areas))
        or not np.array_equal(
            np.bincount(pixel[mask], minlength=m + 1)[1:] * cell, np.array(core_areas)
        )
    ):
        raise ValueError("component count drift")
    # No linkage via a tiny overlap. A substantial second shape either way is a review flag.
    both = grid[1:, 1:]
    sizeable = both >= minimum
    strong = (
        sizeable
        & (both * 2 > size[:, None])
        & (both * 2 > surface[None, :])
        & (sizeable.sum(0)[None, :] == 1)
        & (sizeable.sum(1)[:, None] == 1)
    )
    if np.any(strong.sum(0) > 1) or np.any(strong.sum(1) > 1):
        raise ValueError("many-to-one claim")
    rows = []
    for j in range(n):
        i = int(np.argmax(both[:, j])) if m else None
        amount = 0.0 if i is None else float(both[i, j])
        peers = np.flatnonzero(sizeable[i]) + 1 if amount else np.array([], int)
        rows.append(
            dict(
                core=j + 1,
                top_m2=float(surface[j]),
                cluster=i + 1 if amount else None,
                intersection_m2=amount,
                cluster_m2=float(size[i]) if amount else 0.0,
                cluster_core_m2=float(core_areas[i]) if amount else 0.0,
                matched=bool(strong[:, j].any()),
                parts=(np.flatnonzero(sizeable[:, j]) + 1).tolist(),
                owners=peers.tolist(),
            )
        )
    parts = []
    for i in range(m):
        parts.append(
            dict(
                cluster=i + 1,
                area_m2=areas[i],
                core_m2=core_areas[i],
                no_candidate_m2=float(grid[i + 1, 0]),
                owners=(np.flatnonzero(sizeable[i]) + 1).tolist(),
                match=int(np.argmax(strong[i])) + 1 if strong[i].any() else None,
            )
        )
    return dict(matched=int(strong.sum()), components=parts, candidates=rows)


def decisions(profiles, trial, catalog, opt, layers, area):
    buckets = []
    cfg = profiles["config"]
    if len(layers) != 4:
        raise ValueError("missing contrast")
    for i, (p, t, c) in enumerate(
        zip(profiles["profiles"], trial["rows"], catalog["candidates"], strict=True), 1
    ):
        w = [z["candidates"][i - 1] for z in layers.values()]
        if (
            not all(row["core"] == i for row in [c, t, p, *w])
            or t["official"] != c["building"]
            or p["official"] != c["building"]
            or p["gate"] != c["gate"]
            or p["evidence"] != bt.profile.support(p, cfg)
            or p["gate_roof_fraction"] != c["gate_roof_fraction"]
            or t["trial"] != bt.decision(p, t["upper_top_cells"], t["all_faces"], opt)
            or any(v["top_m2"] != area["E"][i] for v in w)
        ):
            raise ValueError("original candidate drift")
        persisted = all(v["matched"] for v in w)
        state = (
            "quarantine"
            if t["trial"] == "canopy_conflict"
            else "original"
            if c["building"]
            else "secondary"
            if persisted and t["trial"] == "building_review"
            else "unresolved"
        )
        buckets.append(
            dict(
                core=i,
                official=c["building"],
                gate=c["gate"],
                height_m=p["height_p98_m"],
                gate_roof_fraction=c["gate_roof_fraction"],
                trial=t["trial"],
                cloud_all=persisted,
                consistent=sum(v["matched"] for v in w),
                state=state,
                top_m2={z: float(val[i]) for z, val in area.items()},
                faces=c["faces"],
                observed=p["observed_faces"],
            )
        )
    if [r["core"] for r in buckets if r["trial"] == "building_review"] != trial[
        "review"
    ] or [r["core"] for r in buckets if r["trial"] == "canopy_conflict"] != trial[
        "flagged"
    ]:
        raise ValueError("review list drift")
    return buckets


def bound(root, coverage, folder, review, profiles, look):
    meta, g, t, reg, labels, _ = ck.zs.verify(root, coverage)
    product = digest(root / "product/manifest.json")
    p = folder / "components_private.npz"
    cloud = load_json(folder / "components.json")
    trial = load_json(review / "trial.json")
    bands = load_json(profiles / "profiles.json")
    feat = load_json(look / "summary.json")
    orig = root / "bodies"
    second = root / "bodies2"
    cat = load_json(orig / "catalog.json")
    repeat = load_json(second / "catalog.json")
    if (
        cloud["product"] != product
        or cloud["sha256"] != digest(p)
        or cloud["code"] != digest(Path(cs.__file__))
        or cloud["step"] != g["step"]
        or cloud["bindings"]["coverage"] != meta["coverage"]
        or trial["product"] != product
        or bands["product"] != product
        or feat["product"] != product
        or trial["code"] != digest(Path(bt.__file__))
        or bands["code"] != digest(Path(bt.profile.__file__))
        or trial["profile"] != digest(profiles / "profiles.json")
        or trial["measured"] != digest(look / "summary.json")
        or bands["catalog"] != digest(second / "catalog.json")
        or bands["config"] != cloud["config"]
        or feat["options"] != load_json(root / "patch/vote.json")["options"]
        or cloud["height"] != feat["options"]["max_tree_height_m"]
        or cloud["config"] != cs.grid_options()
        or cat["gates"] != bands["gates"]
        or repeat["gates"] != bands["gates"]
        or meta["inputs"]["bodies/catalog.json"] != digest(orig / "catalog.json")
        or any(
            v["binding"] != meta["binding"] or v["sha256"] != digest(k / "cores.npz")
            for k, v in ((orig, cat), (second, repeat))
        )
    ):
        raise ValueError("wrong inventory")
    with (
        np.load(orig / "cores.npz") as c,
        np.load(root / "product/faces.npz") as q,
        np.load(second / "cores.npz") as b,
    ):
        ids = c["candidate"]
        if not np.array_equal(ids, b["candidate"]):
            raise ValueError("changed seed labels")
        for book in (cat, repeat):
            ck.membership(
                book["candidates"], q["label_id"], ids, q["building_instance_id"]
            )
        bid = q["building_instance_id"]
    top = np.where(t["face"] >= 0, ids[t["face"]], 0)
    if ((top > 0) & (labels != 1)).any():
        raise ValueError("wrong projected owner")
    return product, g, reg, t, top, ids, bid, cloud, trial, bands, feat, cat


def run(root, coverage, folder, review, profiles, look, out):
    if out.exists():
        raise FileExistsError(out)
    product, g, reg, t, top, _, _, cloud, trial, bands, feat, cat = bound(
        root, coverage, folder, review, profiles, look
    )
    core = (reg & 3) == 3
    valid = (reg & 1) != 0
    claim = np.where(valid, top, 0)
    n = len(cat["candidates"])
    cell = g["step"] ** 2
    if cloud["area_m2"] != valid.sum() * cell:
        raise ValueError("extent mismatch")
    minimum = cloud["config"]["core_min_area_m2"]
    layers = {}
    areas = {
        name: np.bincount(claim[m], minlength=n + 1) * cell
        for name, m in (("E", valid), ("EC", core), ("outside", valid & ~core))
    }
    if not np.array_equal(areas["E"], areas["EC"] + areas["outside"]):
        raise ValueError("double count")
    with np.load(folder / "components_private.npz", allow_pickle=False) as a:
        for mult in (1, 2):
            for degree in (4, 8):
                k = f"level{mult}_{degree}"
                z = cloud["layers"][k]
                px = a[k]
                if (
                    z["connectivity"] != degree
                    or z["height_m"] != mult * cloud["height"]
                    or np.any(px[~valid])
                ):
                    raise ValueError("unbound layer")
                layers[k] = overlap(
                    px, claim, z["areas"], z["core_areas"], n, cell, minimum, core
                )
    rows = decisions(bands, trial, cat, feat["options"], layers, areas)
    report = dict(
        rows=rows,
        layers=layers,
        cloud=cloud,
        inputs=dict(
            product=product,
            profiles=digest(profiles / "profiles.json"),
            trial=digest(review / "trial.json"),
            cloud=digest(folder / "components.json"),
        ),
        code=digest(Path(__file__)),
        minimum_m2=minimum,
        note="All candidates compared using the effective area. An overlap must have majority in both shapes and a single qualifying partner on each side at each height and connectivity. Secondary means this evidence plus the frozen whole-body check, not official acceptance. No point filling, edits to object IDs, labels or geometry, or use of evaluation photographs.",
    )
    publish(out, report)
    print(
        "matched",
        {k: v["matched"] for k, v in layers.items()},
        "secondary",
        [p["core"] for p in rows if p["state"] == "secondary"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "coverage", "folder", "review", "profiles", "look", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
