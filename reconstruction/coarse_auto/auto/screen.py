"""A wall-band and sightline screen on frozen geometry. Store evidence at each altitude, no global shrinkage."""

import warnings

import numpy as np
import shapely as sh
from scene import (
    boxcells,
    data,
    depth,
    dest,
    dets,
    dump,
    file,
    job,
    masks,
    mesh,
    project,
    site,
    xy,
)
from support import getsite, support


def samples(s):
    a = data(s)[4]
    Q = getsite(s)
    H, W = a["src"].shape
    ok = Q["obs"] & ~Q["bad"] & ~Q["wet"] & ~Q["bld"] & (Q["num"] >= 2)
    labels = []
    probes = []
    foot = []
    out = {}
    for k, b in data(s)[5].items():
        if b["cls"] != "building":
            continue
        poly = sh.orient_polygons(sh.from_geojson(b["polygon"]))
        p = np.array(poly.exterior.coords)
        v, f = mesh(s, k)
        h = b["top"] - b["bottom"]
        rec = dict(
            id=k,
            status=b["status"],
            old_height=h,
            old_area=poly.area,
            roof=b.get("roof_form"),
            clipped=b.get("clipped"),
            polygon=b["polygon"],
            holes=len(poly.interiors),
            bottom=b["bottom"],
            top=b["top"],
        )
        cap = boxcells(poly, a["src"].shape, 5)
        q = xy(cap, W)
        mask = (
            ok.ravel()[cap]
            & (sh.distance(poly.exterior, sh.points(q)) <= 2.1)
            & ~sh.contains_xy(poly, *q.T)
        )
        anchors = cap[mask]
        groundZ = a["h"].ravel()[anchors]
        X = xy(anchors, W)
        rec.update(
            anchors=anchors,
            base_range=np.percentile(groundZ, [10, 50, 90]) if len(anchors) else None,
        )
        begin = len(foot)
        for ind, (x, y) in enumerate(zip(p[:-1], p[1:])):
            d = y - x
            L = np.linalg.norm(d)
            if L < 0.18:
                continue
            n = np.r_[d[1], -d[0]] / L
            N = int(np.ceil(L / 0.4))
            ts = (np.arange(N) + 0.5) / N
            for t in ts:
                c = x + t * d
                u = X - c
                sel = (u @ n > 0.15) & (np.linalg.norm(u, axis=1) < 2.5)
                base = np.median(groundZ[sel]) if sel.sum() >= 3 else b["bottom"]
                if not (1.3 < b["top"] - base < max(3, h + 1.5)):
                    base = b["bottom"]
                # Potential wall probes at multiple heights. Eave and base are not assumed to share a footprint verdict.
                z = base + np.minimum(
                    np.array([0.36, 0.92, 1.55, 2.16]),
                    np.array([0.20, 0.42, 0.67, 0.86]) * (b["top"] - base),
                )
                labels.append(k)
                foot.append(np.r_[c, base, n, ind, sel.sum(), L / N])
                probes.append(np.c_[np.broadcast_to(c, (4, 2)), z])
        rec.update(start=begin, end=len(foot))
        out[k] = rec
    return out, np.array(foot).reshape(-1, 8), np.array(probes).reshape(-1, 4, 3)


def run(s):
    d, mp, dp, fs, a, inv, o = data(s)
    rec, foot, probes = samples(s)
    a["src"].shape[1]
    if not len(rec):
        dump(dest(s) / "lowrise_screen.json", {})
        return
    X = probes.reshape(-1, 3)
    n = np.repeat(foot[:, 3:5], 4, axis=0)
    N = len(X)
    F = len(fs)
    flags = np.zeros((F, N), "u1")
    ax = np.full((F, N), np.nan, "f")
    reach = np.zeros((F, N), "f")
    group = np.zeros((F, N), "i1")
    for j, (name0, f) in enumerate(fs.items()):
        R, t, C, K, w, h = f
        p = X + o
        V = C - p
        u = V / np.linalg.norm(V, axis=1)[:, None]
        front = (n * u[:, :2]).sum(1)
        # Near-vertical views cannot supply a decisive lower-wall claim.
        pass0 = front > 0.21
        uv, z, ok = project(p, f)
        i = np.where(pass0 & ok & (uv.min(1) > 2) & (uv[:, 0] < w - 2) & (uv[:, 1] < h - 2))[0]
        if not len(i):
            continue
        dep = depth(file(job["frames"][j]["depth"]))
        seg = masks(dep.shape, dets(s, name0, "new"), False)
        x, y = np.floor(uv[i]).astype(int).T
        ii = (np.r_[0, -1, 1, 0, 0], np.r_[0, 0, 0, -1, 1])
        D = dep[y[:, None] + ii[0], x[:, None] + ii[1]].astype(float)
        D[D <= 0] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(D, axis=1)
            rough = np.nanmedian(abs(D - med[:, None]), axis=1)
        good = (np.isfinite(D).sum(1) >= 3) & (rough < 0.27)
        lab = seg[y, x]
        occluder = (lab & 108) > 0
        # Residual along the ray's optical axis, and the signed distance BEHIND this proposed wall.
        delta = med - z[i]
        forward = (med / z[i] - 1) * np.sum(n[i] * V[i, :2], axis=1)
        group[j, i] = np.floor(np.arctan2(V[i, 1], V[i, 0]) * 6 / np.pi + 0.5).astype(int) % 12
        ax[j, i] = delta
        reach[j, i] = forward
        code = np.ones(len(i), "u1")
        code[good & ~occluder] = 2
        code[good & (delta < -0.36)] = 3
        code[good & ~occluder & (abs(delta) < 0.30) & (abs(forward) < 0.16)] = 4
        code[good & ~occluder & (delta > 0.55) & (forward > 0.27)] = 5
        flags[j, i] = code
        if j % 35 == 0:
            print(s, "ray plane", j, F, N, flush=True)

    def dist(code):
        mask = flags == code
        return mask.sum(0).reshape(-1, 4), sum(
            (mask & (group == i)).any(0) for i in range(12)
        ).reshape(-1, 4)

    hit, hs = dist(4)
    clear, cs = dist(5)
    cover, c0 = dist(3)
    # Strong crossings flag a discrepancy. They do not specify a road, office door or through passage.
    solid = (hit >= 3) & (hs >= 2)
    free = (clear >= 3) & (cs >= 2)
    status = np.sum(free[:, :2], 1) == 2
    conflict = (solid & free).any(1)
    wall = solid[:, :3].sum(1) >= 2
    for k, row in rec.items():
        l = slice(row["start"], row["end"])
        s0 = foot[l, 7]
        w = wall[l] & ~status[l] & ~conflict[l]
        c = status[l] & ~wall[l] & ~conflict[l]
        tag = np.full(len(c), 0)
        tag[w] = 1
        tag[c] = 2
        tag[(status[l] & wall[l]) | conflict[l]] = 3
        row.update(
            perimeter=s0.sum(),
            support_m=s0[w].sum(),
            conflict_m=s0[tag == 3].sum(),
            behind_m=s0[c].sum(),
            unknown_m=s0[tag == 0].sum(),
            ground_observable_m=s0[foot[l, 6] >= 3].sum(),
            screen=tag.astype(int),
            decision="preserve parent. Geometry-only screen does not authorize wall removal.",
        )
    print(
        s,
        "building",
        len(rec),
        "rays",
        flags.shape,
        "front",
        int((flags > 0).sum()),
        "hits",
        (flags == 4).sum(),
        "passes",
        (flags == 5).sum(),
    )
    print(
        "largest openings",
        sorted([(round(q["behind_m"], 2), k) for k, q in rec.items()], reverse=True)[:8],
    )
    print(
        "most supported",
        sorted([(round(q["support_m"], 2), k) for k, q in rec.items()], reverse=True)[:8],
    )
    dump(dest(s) / "lowrise_screen.json", rec)
    np.savez_compressed(
        dest(s) / "wall_samples.npz",
        foot=foot,
        probes=probes,
        flags=flags,
        ray_delta=ax,
        back_m=reach,
        azim=group,
        hit=hit,
        hitaz=hs,
        through=clear,
        throughaz=cs,
    )


if __name__ == "__main__":
    support(site)
    run(site)
