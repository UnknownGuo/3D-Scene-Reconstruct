"""Verify a ground delta by independent polygon intersection and old photo checks.

Lightweight counts and digests only. Never include points, image IDs or paths.
"""

import argparse
from pathlib import Path
import numpy as np
from scratch.m3.qa import ground_surface as gs
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest


def validate_arrays(d, labels, old_evidence):
    if set(d) != {"source_face", "old", "label", "old_evidence", "evidence"}:
        raise ValueError("unexpected face delta")
    ids = d["source_face"]
    if (
        ids.ndim != 1
        or not len(ids)
        or any(a.dtype.kind not in "iu" or a.shape != ids.shape for a in d.values())
        or ids.min() < 0
        or ids.max() >= len(labels)
        or (np.diff(ids.astype(np.int64)) <= 0).any()
        or labels.shape != old_evidence.shape
        or labels.ndim != 1
        or (d["old"] != 5).any()
        or (d["label"] != 2).any()
        or (d["evidence"] != 2).any()
        or not np.array_equal(old_evidence[ids], d["old_evidence"])
        or not np.array_equal(labels[ids], d["old"])
        or not np.isin(old_evidence[ids], [1, 2]).all()
    ):
        raise ValueError("wrong face ID, class, or evidence")
    return ids


def load_delta(root, path, t):
    doc = load_json(path / "summary.json")
    screen, a = gs.load_screen(path)
    patch = path / "soil_to_paving.npz"
    if (
        doc["screen"] != digest(path / "screen.json")
        or any(doc[k] != v for k, v in screen.items())
        or doc["patch"] != digest(patch)
        or doc["face_code"] != digest(Path(gs.wf.__file__))
        or doc["measure_code"] != digest(Path(gs.wf.ext.__file__))
        or doc["bound"]["product"] != digest(root / "product/manifest.json")
    ):
        raise ValueError("unbound delta")
    with np.load(root / "product/faces.npz") as z, np.load(patch) as w:
        lab, ev = z["label_id"], z["evidence_type"]
        ids = validate_arrays(dict(w), lab, ev)
        gs.wf.ext.check_sources(z, ids, 5)
    seeds = np.zeros(t["face"].shape, bool)
    seeds.ravel()[a["flat"][a["agreed"] == 2]] = True
    if (
        len(ids) != doc["steps"]["anchored"]
        or not np.array_equal(a["source_face"], t["face"].ravel()[a["flat"]])
        or np.any(np.isin(t["face"], ids) & ~seeds)
    ):
        raise ValueError("changed outside suggested centres")
    return doc, a, lab, ev, ids, seeds


def intersections(xyz, g, mask, terrain, tol):
    """Independently clip actual metre triangles against all candidate squares."""
    import shapely as sh

    count = len(xyz)
    if (
        not count
        or mask.shape != terrain.shape
        or mask.dtype != bool
        or xyz.shape != (count, 3, 3)
        or not np.isfinite(xyz).all()
    ):
        raise ValueError("wrong projection data")
    step = g["step"]
    origin = np.array([g["x0"], g["y0"]])
    q = xyz[:, :, :2]
    lo = np.floor((q.min(1) - origin) / step).astype(int)
    hi = np.floor((q.max(1) - origin) / step).astype(int)
    if (lo < 0).any() or (hi >= mask.shape[::-1]).any():
        raise ValueError("escaped survey")
    nx, ny = (hi - lo + 1).T
    owners = np.repeat(np.arange(count), nx * ny)
    pos = np.arange(len(owners)) - np.repeat(np.cumsum(nx * ny) - nx * ny, nx * ny)
    x = lo[owners, 0] + pos % nx[owners]
    y = lo[owners, 1] + pos // nx[owners]
    left, bottom = origin[:, None] + step * np.vstack((x, y))
    square = sh.box(left, bottom, left + step, bottom + step)
    poly = sh.polygons(q)
    clipped = sh.area(sh.intersection(poly[owners], square))
    check = np.bincount(owners, weights=clipped, minlength=count)
    err = abs(check - sh.area(poly))
    h = terrain[y, x]
    valid = (
        mask[y, x]
        & np.isfinite(h)
        & (np.max(abs(xyz[owners, :, 2] - h[:, None]), axis=1) <= tol)
    )
    if (
        not sh.is_valid(poly).all()
        or not np.isfinite(check).all()
        or (check <= 0).any()
        or (err > 1e-9).any()
        or np.any((clipped > 0) & ~valid)
    ):
        raise ValueError("surface exceeds allowed area or local height")
    return dict(
        pairs=len(owners),
        positive_area=int((clipped > 0).sum()),
        max_drift_m2=float(err.max()),
        sum_m2=float(check.sum()),
        outside=0,
        library=sh.__version__,
    )


def prior_checks(path, survey, report, ids, base):
    pts = load_json(path / "projection_private.json")["records"]
    doc = load_json(report)
    if (
        doc["split"] != "val"
        or doc["projection"] != digest(path / "projection_private.json")
        or digest(path / "summary.json") != survey
        or len(pts) != len(doc["sample"])
    ):
        raise ValueError("mismatched pilot points")
    site = np.array([p["face"] for p in pts])
    if len(np.unique(site)) != len(site) or site.min() < 0 or site.max() >= len(base):
        raise ValueError("bad review faces")
    obs = np.array([o["photo"] or 0 for o in doc["sample"]])
    changed = np.isin(site, ids)
    prev = base[site]
    if np.any(prev[changed] != 5) or [p["id"] for p in pts] != list(
        range(1, len(pts) + 1)
    ):
        raise ValueError("stale baseline")
    affected = [o["ordinal"] for o, k in zip(doc["sample"], changed, strict=True) if k]
    return dict(
        input=digest(report),
        sites=len(site),
        changed=affected,
        readings=np.bincount(obs[changed], minlength=8).tolist(),
        outcomes=gs.gv.cp.compare(prev, np.where(changed, 2, prev), obs),
    )


def audit(root, coverage, path, earlier, held, old_report, held_report, report):
    import building_instances as bi

    if report.exists():
        raise FileExistsError(report)
    m, g, t, reg, lab, ev = gs.gl.cc.zone_summary.verify(root, coverage)
    doc, a, base, prev, ids, seeds = load_delta(root, path, t)
    cfg = gs.gl.options(Path(gs.gl.__file__).with_suffix(".json"))
    ground = gs.gl.ground_mask(t, reg, cfg["geometry"])
    if not np.all(ground[seeds] & (lab[seeds] == 5)):
        raise ValueError("wrong ground basis")
    v, f, e, _ = bi.load_mesh_entry(root / "bound/mesh_manifest.json", "A")
    if digest(Path(e["path"])) != m["binding"]["mesh"]:
        raise ValueError("different mesh")
    xyz = v[f[ids]].astype(float)
    clipped = intersections(
        xyz, g, seeds, t["terrain"], cfg["geometry"]["ground_delta_m"]
    )
    rt = gs.gl.cc.scene(v, f)
    first, _ = gs.wf.ext.geo.topdown(
        rt, xyz[:, :, :2].mean(1), float(v[:, 2].max() + 50.0)
    )
    if (
        not np.array_equal(first, ids)
        or abs(clipped["sum_m2"] - doc["areas"]["xy_sum_m2"]) > 1.0e-7
    ):
        raise ValueError("surface failed top visibility")
    lab2 = base.copy()
    ev2 = prev.copy()
    lab2[ids] = 2
    ev2[ids] = 2
    new, new_ev = gs.gl.cc.zone_summary.raster(t["face"], lab2, ev2)
    if not np.array_equal(new == 8, lab == 8) or not np.array_equal(new == 0, lab == 0):
        raise ValueError("changed holes")
    for key, zone in (
        ("E", (reg & 1) > 0),
        ("EC", (reg & 3) == 3),
        ("outside", (reg & 3) == 1),
    ):
        if np.bincount(new[zone], minlength=9).tolist() != doc["mask"][key][
            "final_counts"
        ] or np.any(new_ev[zone & (new != lab)] != 2):
            raise ValueError("changed support")
    q = load_json(held_report)
    if (
        q["train_hash"] != doc["hold"]
        or q["train"]["bound"] != doc["bound"]
        or load_json(old_report)["product"] != doc["bound"]["product"]
    ):
        raise ValueError("wrong earlier review")
    historic = prior_checks(
        earlier, load_json(old_report)["sources"]["sample"], old_report, ids, base
    )
    pilot = prior_checks(held, q["study"], held_report, ids, base)
    if not set(pilot["changed"]) <= {
        x["ordinal"] for x in q["sample"] if x["suggested"] == 2
    }:
        raise ValueError("retained site altered")
    figures = {}
    for name in ("E", "EC"):
        figures[name] = gs.gl.cc.zone_summary.write_map(
            path / f"ground_{name}.png", reg, new, m["palette"], name
        )
    data = dict(
        **doc,
        projection=clipped,
        audit_code=digest(Path(__file__)),
        delta_digest=digest(path / "summary.json"),
        maps=figures,
        diagnostic=historic,
        holdout=pilot,
    )
    publish(report, data)
    print("whole triangles", len(ids), clipped, figures, flush=True)
    print("previous held out", pilot["readings"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in "root coverage path earlier held old_report held_report report".split():
        p.add_argument(k, type=Path)
    audit(**vars(p.parse_args()))
