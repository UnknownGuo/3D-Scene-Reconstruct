"""Select up to four distinct, separated roof checks per candidate.

Keep all four quadrant outcomes. Do not look at any photograph to select a
quadrant, interpolate holes, or replace a point rejected by paired visibility.
"""

from pathlib import Path
import argparse
import numpy as np

from scratch.m3.qa import body_profiles as bp
from scratch.m3.train_workspace import digest
from scratch.m3.rf.solve import load_json, publish


def spread(mask, face, center, radius):
    if (
        not np.isfinite(radius)
        or radius <= 0
        or face.shape != mask.shape
        or not mask[center]
        or np.any(face[mask] < 0)
    ):
        raise ValueError("unusable roof support")
    py, px = np.where(mask)
    med = np.median(px), np.median(py)
    quadrant = (px >= med[0]).astype(int) + 2 * (py >= med[1])
    anchors = [center]
    choices = []
    for j in range(4):
        keep = quadrant == j
        for y, x in anchors:
            keep &= ((py - y) ** 2 + (px - x) ** 2 >= radius**2) & (
                face[py, px] != face[y, x]
            )
        if not keep.any():
            choices.append(None)
            continue
        y, x = py[keep], px[keep]
        h, w = y.min(), x.min()
        local = np.zeros((y.max() - h + 1, x.max() - w + 1), bool)
        local[y - h, x - w] = True
        (a, b), _, _ = bp.middle(local)
        p = int(a + h), int(b + w)
        anchors.append(p)
        choices.append(p)
    return choices


def run(root, coverage, bdir, profiles, opts, out):
    import building_instances as bi

    if out.exists():
        raise FileExistsError(out)
    d, g, t, _, _, _ = bp.zones.verify(root, coverage)
    controls = load_json(profiles / "profiles.json")
    catalog = load_json(bdir / "catalog.json")
    originals = load_json(profiles / "anchors_private.json")
    if (
        controls["product"] != digest(root / "product/manifest.json")
        or controls["catalog"] != digest(bdir / "catalog.json")
        or catalog["sha256"] != digest(bdir / "cores.npz")
        or catalog["binding"] != d["binding"]
        or controls["gates"] != digest(Path(bi.__file__))
        or controls["config"] != bi.GATES
        or originals["sources"] != digest(profiles / "profiles.json")
    ):
        raise ValueError("foreign roof controls")
    orig = {p["core"]: p for p in originals["points"] if p["kind"] == "roof"}
    b = bp.bodies.read(root / "bound/mesh_manifest.json", root / "semantic")
    if b.binding != d["binding"]:
        raise ValueError("modified geometry")
    nz = bp.bodies.geometry(b)[2]
    with np.load(bdir / "cores.npz", allow_pickle=False) as a:
        cores = a["candidate"]
    face = t["face"]
    top = np.where(face >= 0, cores[face], 0)
    minimum = load_json(opts)["spacing"]
    points = []
    rows = []
    for rec, prev in zip(catalog["candidates"], controls["profiles"], strict=True):
        i = rec["core"]
        if prev["core"] != i:
            raise ValueError("changed core order")
        a, _, b1 = rec["z_p02_p50_p98_m"]
        y, x = np.where(top == i)
        j = (nz[face[y, x]] > bi.ROOF_ABS_NZ) & (t["top"][y, x] >= (a + b1) / 2)
        mask = np.zeros(face.shape, bool)
        mask[y[j], x[j]] = True
        if abs(mask.sum() * g["step"] ** 2 - prev["upper_top_m2"]) > 1.0e-6:
            raise ValueError("roof support changed")
        first = bp.middle(mask)
        row = dict(core=i, slots=[None] * 4)
        rows.append(row)
        if first is None:
            continue
        center = first[0]
        if face[center] != orig[i]["face"] or not np.allclose(
            bp.xy_of(np.array([center[0] * g["nx"] + center[1]]), g)[0],
            orig[i]["xyz"][:2],
            atol=1.0e-6,
            rtol=0,
        ):
            raise ValueError("changed primary anchor")
        slots = spread(mask, face, center, minimum / g["step"])
        for k, pos in enumerate(slots):
            if pos is None:
                continue
            y, x = pos
            coord = bp.xy_of(np.array([y * g["nx"] + x]), g)[0]
            key = f"C{i:02d}-Q{k + 1}"
            points.append(
                dict(
                    id=key,
                    core=int(i),
                    kind="roof",
                    xyz=[*map(float, coord), float(t["top"][y, x])],
                    face=int(face[y, x]),
                )
            )
            row["slots"][k] = key
    out.mkdir(parents=True)
    publish(
        out / "summary.json",
        dict(
            code=digest(Path(__file__)),
            product=controls["product"],
            profiles=digest(profiles / "profiles.json"),
            spacing_m=minimum,
            rows=rows,
            note="Four additional observed-or-inferred upper roof sites. Split by the two medians in the top view. No reuse of a face or of a point closer than the specified spacing within a candidate. Null means the quadrant supplied no eligible site.",
        ),
    )
    publish(
        out / "anchors_private.json",
        dict(
            product=controls["product"],
            sources=digest(out / "summary.json"),
            points=points,
        ),
    )
    print(len(rows), "candidates", len(points), "additional locations")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "coverage", "bdir", "profiles", "opts", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
