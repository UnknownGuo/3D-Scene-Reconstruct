"""Describe empty depth columns without moving the footprint or filling gaps.

Compare attempted sight lines to the same nominal ground plane used in
the coverage estimate. The plane is used for diagnostics only.
"""

import argparse
from pathlib import Path
import re
import numpy as np
from scipy import ndimage

from scratch.m3.qa import depth_columns as dc, view_support
from scratch.m3.qa.surface_audit import region_codes, REGIONS
from scratch.m3.refine import geometry, terrain_grid
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest


def frame_limits(text, names):
    blocks = text.split("Processing view ")[1:]
    if len(blocks) != 2 * len(names):
        raise ValueError("missing stages")
    limits = {}
    for row in blocks[len(names) :]:
        nm = row.split(" for ", 1)[1].splitlines()[0].strip()
        low = [float(v) for v in re.findall(r"\] depth_min:\s*([-+0-9.eE]+)", row)]
        high = [float(v) for v in re.findall(r"\] depth_max:\s*([-+0-9.eE]+)", row)]
        if (
            len(low) != 1
            or len(high) != 1
            or nm in limits
            or not 0 < low[0] < high[0]
            or not np.isfinite(high[0])
        ):
            raise ValueError("ambiguous range limits")
        limits[nm] = (low[0], high[0])
    if set(limits) != set(names):
        raise ValueError("different view set")
    return limits


def sightline(records, idx, z, uv, d, n, lim, k, tol):
    if not len(idx):
        return
    records["inside"][idx] += 1
    in_range = (z >= lim[0]) & (z <= lim[1])
    ids = idx[in_range]
    records["in_range"][ids] += 1
    u, v = uv[in_range].T
    x, y = np.floor(u).astype(int), np.floor(v).astype(int)
    norm = np.sum(n[:, y, x] ** 2, axis=0)
    depth = d[y, x]
    ok = (depth > 0) & (norm > 0.9**2) & (norm < 1.1**2)
    ray_scale = np.sqrt(1 + ((u - k[2]) / k[0]) ** 2 + ((v - k[3]) / k[1]) ** 2)
    delta = (depth - z[in_range]) * ray_scale
    if not np.isfinite(delta).all() or not np.isfinite(norm).all():
        raise ValueError("invalid sampled depth")
    records["available"][ids[ok]] += 1
    records["nearer"][ids[ok & (delta < -tol)]] += 1
    records["similar"][ids[ok & (np.abs(delta) <= tol)]] += 1


def zero(n):
    return {
        k: np.zeros(n, dtype="u2")
        for k in ("inside", "in_range", "available", "nearer", "similar")
    }


def evaluate(ws, poses, names, mat, recs, pos, bounds, tol):
    v = zero(len(pos))
    for j, nm in enumerate(names, 1):
        pose = poses[nm]
        d = n = None
        for start in range(0, len(pos), 120000):
            pts = pos[start : start + 120000]
            uv, ok, z = view_support.project(pts, mat, pose)
            if not ok.any():
                continue
            if d is None:
                d, n = dc.maps(ws, nm, pose, recs[nm])
            sightline(
                v,
                start + np.flatnonzero(ok),
                z[ok],
                uv[ok],
                d,
                n,
                bounds[nm],
                pose[2],
                tol,
            )
        del d, n
        if j % 100 == 0:
            print("nominal projections", j, flush=True)
    return v


def summary(v, view_min):
    a = v["inside"]
    b = v["in_range"]
    c = v["available"]
    d = v["nearer"]
    e = v["similar"]
    if (
        view_min < 1
        or any(x.shape != a.shape or x.dtype.kind != "u" for x in v.values())
        or np.any(a < b)
        or np.any(b < c)
        or np.any(c.astype(int) < d.astype(int) + e)
    ):
        raise ValueError("bad sight-line counts")
    q = dict(
        no_frame=a == 0,
        no_in_range=(a > 0) & (b == 0),
        no_measure=(b > 0) & (c == 0),
        all_nearer=(c > 0) & (d == c),
        other_measure=(c > 0) & (d != c),
    )
    if sum(int(x.sum()) for x in q.values()) != len(a):
        raise ValueError("partition error")
    return dict(
        cells=len(a),
        partition={k: int(x.sum()) for k, x in q.items()},
        fewer_views=int((a < view_min).sum()),
        fewer_in_range=int((b < view_min).sum()),
        any_similar=int((e > 0).sum()),
        at_least_min_measured=int((c >= view_min).sum()),
        multiple_all_nearer=int(((c >= view_min) & (d == c)).sum()),
        projected=geometry.stats(a),
        in_range=geometry.stats(b),
        available=geometry.stats(c),
    )


def clusters(reg, ids, v, key, k, minimum):
    eligible = np.isin(reg, REGIONS[key])
    mask = np.zeros(reg.shape, bool)
    mask.ravel()[ids] = True
    mask &= eligible
    label, n = ndimage.label(mask, ndimage.generate_binary_structure(2, 1))
    areas = np.bincount(label.ravel(), minlength=n + 1)[1:]

    def take(yes):
        return summary({name: t[yes] for name, t in v.items()}, minimum)

    all_missing = take(mask.ravel()[ids])
    if int(areas.sum()) != all_missing["cells"]:
        raise ValueError("lost component")
    result = []
    order = np.argsort(-areas, kind="stable")[:k]
    if len(order) > 0:
        slices = ndimage.find_objects(label)
        for i in order:
            y, x = slices[i]
            yes = label.ravel()[ids] == i + 1
            p = take(yes)
            if p["cells"] != areas[i]:
                raise ValueError("different patch size")
            result.append(
                dict(component=int(i + 1), **p, box=[x.start, y.start, x.stop, y.stop])
            )
    return dict(
        total=int(eligible.sum()),
        summary=all_missing,
        components=int(n),
        largest=result,
    )


def run(ws, inputs, coverage, origin, columns, config, out):
    if out.exists():
        raise FileExistsError(out)
    cfg = load_json(config)
    k = cfg["component_count"]
    tol = cfg["range_tolerance_m"]
    minimum = cfg["required_views"]
    if (
        type(k) is not int
        or k < 1
        or type(minimum) is not int
        or minimum < 1
        or not np.isfinite(tol)
        or tol <= 0
    ):
        raise ValueError("bad controls")
    names, poses, mat, recs = dc.frozen(ws, inputs, origin)
    g, m = geometry.grid_data(coverage)
    h = load_json(coverage / "coverage_summary.json")["ground_z"]
    c = load_json(columns / "columns.json")
    bind = c["binding"]
    grid = c["grid"]
    if (
        digest(ws / "inventory.json") != bind["inventory"]
        or bind["workspace"] != digest(ws / "train_workspace.json")
        or bind["extent"] != digest(coverage / "coverage_summary.json")
        or bind["origin"] != digest(origin)
        or bind["coverage"] != digest(coverage / "coverage_masks.npz")
        or not np.array_equal(mat, c["matrix"])
        or digest(columns / "frames.npz") != c["sha256"]
        or not np.isfinite(h)
    ):
        raise ValueError("mismatched measurement")
    reg = region_codes(g, m, grid)
    with np.load(columns / "frames.npz", allow_pickle=False) as data:
        count = data["count"]
    if (
        count.shape != reg.shape
        or count.dtype.kind != "u"
        or dc.tally(count, reg, grid["step"] ** 2, c["config"]["min_views"])
        != c["areas_m2"]
    ):
        raise ValueError("unverified support map")
    ids = np.flatnonzero(np.isin(reg, REGIONS["E"]) & (count == 0))
    pos = np.column_stack((terrain_grid.xy_of(ids, grid), np.full(len(ids), h)))
    log = ws / "patch.log"
    limits = frame_limits(log.read_text(), names)
    v = evaluate(ws, poses, names, mat, recs, pos, limits, tol)
    report = {
        key: clusters(reg, ids, v, key, k, minimum)
        for key in ("E", "EC", "outside", "semantic", "geometry_only")
    }
    for key, row in report.items():
        if row["summary"]["cells"] * grid["step"] ** 2 != c["areas_m2"][key]["none"]:
            raise ValueError("zone mismatch")
    out.mkdir(parents=True)
    target = out / "sight.npz"
    np.savez_compressed(target, index=ids, **v)
    with np.load(target) as data:
        if not np.array_equal(data["index"], ids) or any(
            not np.array_equal(data[nm], x) for nm, x in v.items()
        ):
            raise ValueError("array verification failed")
    publish(
        out / "empty.json",
        dict(
            code=digest(Path(__file__)),
            columns=digest(columns / "columns.json"),
            patch_log=digest(log),
            sha256=digest(target),
            cell_m2=grid["step"] ** 2,
            config=cfg,
            z_m=h,
            zones=report,
            note="Study of empty cells only. Four-connected components within each reporting zone. In-frame nominal ground rays checked against logged axial depth range, then against geometric training depth. A nearer hit may indicate foreground, terrain, misregistration or a wrong depth. The nominal plane is never inserted in the scene.",
        ),
    )
    print({k: r["summary"]["partition"] for k, r in report.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ["ws", "inputs", "coverage", "origin", "columns", "config", "out"]:
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
