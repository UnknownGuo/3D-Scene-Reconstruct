"""Scale-space separation of elevated roofs. No seed coordinates or prescribed number of buildings."""

from collections import Counter

import cv2
import numpy as np
import shapely as sh
import trimesh as tm
from scipy import ndimage as ndi
from shapely.geometry import Polygon

from common import (
    Scene,
    base,
    close,
    components,
    dil,
    groupfile,
    opening,
    png,
    qtiles,
    save,
    tile_name,
)


def contours(mask, g, offset=(0, 0), tol=1.0, min_hole=10.0):
    cs, links = cv2.findContours(mask.astype("uint8"), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if links is None:
        return []

    def coords(i):
        return (cs[i].reshape(-1, 2) + np.asarray(offset) + 0.5) * g.s + g.origin

    rings = []
    for i, c in enumerate(cs):
        if links[0, i, 3] >= 0 or len(c) < 3:
            continue
        sub = []
        j = links[0, i, 2]
        while j >= 0:
            if len(cs[j]) >= 3 and abs(cv2.contourArea(cs[j])) * g.s**2 > min_hole:
                sub.append(coords(j))
            j = links[0, j, 0]
        p = Polygon(coords(i), sub).buffer(0)
        if p.area < 0.5:
            continue
        p = p.buffer(0.46 * g.s, join_style="mitre", mitre_limit=1.6).simplify(
            tol, preserve_topology=True
        )
        rings.extend(components(p))
    return rings


def edgesnap(ring, tol):
    # Estimate a dominant right-angle frame while retaining long oblique edges, setbacks and courtyard notches.
    p = np.array(ring.coords)[:-1]
    if len(p) < 4:
        return p
    q = np.roll(p, -1, 0)
    e = q - p
    L = np.linalg.norm(e, axis=1)
    t = np.arctan2(e[:, 1], e[:, 0])
    hist = np.average(np.exp(t * 4j), weights=L**1.45)
    if abs(hist) < 0.5:
        return p
    axis = np.angle(hist) * 0.25
    dt = (axis - t + np.pi / 4) % (np.pi / 2) - np.pi / 4
    good = (abs(dt) < np.deg2rad(13.5)) & (abs(np.sin(dt)) * L < 3 * tol)
    r = np.where(good, t + dt, t)
    u = np.stack([np.cos(r), np.sin(r)], 1)
    center = (p + q) * 0.5
    new = p.copy()
    for j in range(len(p)):
        a = np.stack([u[j - 1], -u[j]], 1)
        if abs(np.linalg.det(a)) < 0.3:
            continue
        v = center[j - 1] + np.linalg.solve(a, center[j] - center[j - 1])[0] * u[j - 1]
        if np.linalg.norm(v - p[j]) < min(tol * 1.54, 0.45 * min(L[j - 1], L[j])):
            new[j] = v
    return new


def regularize(p, tol):
    p = p.simplify(tol * 0.53)
    t = Polygon(edgesnap(p.exterior, tol), [edgesnap(k, tol) for k in p.interiors])
    if t.is_valid and abs(t.area / p.area - 1) < 0.10 and t.hausdorff_distance(p) < 2 * tol:
        return t
    return p


def vectorize(q, g, offset, tol):
    p = contours(q, g, offset, tol, max(8, tol * 3.0))
    return [regularize(k, tol) for k in p if k.area >= 14]


def solid(poly, bottom, top):
    return tm.creation.extrude_polygon(
        sh.orient_polygons(poly), height=float(top - bottom), engine="earcut"
    ).apply_translation([0, 0, bottom])


def quantile(a, q, default):
    return float(np.percentile(a, q)) if len(a) else default


def candidates(grid, d, cloud, policy=None):
    g = grid
    s = g.s
    h = d["height"]
    z = d["top"]
    lab = d["label"]
    valid = d["valid"]
    veg = cloud["leaf"] / np.maximum(1.0, cloud["high"])
    roof = (lab == 1) | (d["buildings"] > 0)
    up = d["up"]
    evidence = (cloud["cnt"] > 0) & (np.abs(cloud["maxz"] - z) < 1.45)
    variance = np.abs(z - ndi.median_filter(np.where(valid, z, d["terrain"]), size=5))
    flat = valid & (up > 0.79) & (variance < 0.61)
    # Broad vertical bands prevent a parking canopy or podium from merging into its much taller neighbour.
    bands = (policy or {}).get("height_bands_m", [3.15, 13.4, 32.0])
    taken = np.zeros_like(valid)
    candidates = []
    rejected = []
    height_class = np.zeros(g.shape, "u1")
    for level in reversed(range(len(bands))):
        low = bands[level]
        upper = bands[level + 1] if level + 1 < len(bands) else np.inf
        allowed = valid & (h >= low) & (h < upper) & ~taken
        if level == 0:
            core = allowed & (
                (roof & ((veg < 0.58) | (cloud["high"] < 2)))
                | ((veg < 0.13) & flat & evidence & (h > 4.0) & (cloud["cnt"] >= 4) & (lab != 3))
            )
            core = core & ~dil(taken, 0.65 / s)
        else:
            core = allowed & ((h > 25) | (veg < 0.45) | roof)
        q = opening(close(core, 0.86 / s), 1.06 / s)
        q = opening(q, 0.8 / s)
        n, labels, stats, cc = cv2.connectedComponentsWithStats(q.astype("uint8"), 8)
        for j in range(1, n):
            x, y, w, b, count = map(int, stats[j])
            if count * s * s < 24:
                continue
            u0 = max(x - 5, 0)
            v0 = max(y - 5, 0)
            region = np.s_[v0 : y + b + 5, u0 : x + w + 5]
            m = labels[region] == j
            sel = m & allowed[region]
            nsel = int(sel.sum())
            if nsel < 10:
                continue
            values = h[region][sel]
            p65 = np.percentile(values, 65)
            rid = roof[region][sel].mean()
            f0 = flat[region][sel].mean()
            sp = evidence[region][sel].mean()
            green = (veg[region][sel] > 0.35).mean()
            height_ok = np.mean(abs(values - p65) < 1.8)
            size = m.sum() * s * s
            note = dict(
                level=level,
                area=size,
                height=p65,
                seed=rid,
                flat=f0,
                support=sp,
                green=green,
                center=g.xy(*cc[j][::-1]),
            )
            # Flat high surfaces may have few labels. Require 3-D evidence to recover them.
            if level == 0:
                ok = (rid > 0.17 and f0 > 0.35 and sp > 0.16 and green < 0.55) or (
                    size > 62
                    and height_ok > 0.73
                    and sp > 0.54
                    and green < 0.11
                    and f0 > 0.75
                    and p65 > 4.2
                )
            else:
                ok = (
                    rid > 0.14
                    or (size > 95 and sp > 0.24 and height_ok > 0.40 and f0 > 0.43 and green < 0.21)
                    or (p65 >= 32 and size >= 140 and sp > 0.045)
                ) and (sp > 0.05 or rid > 0.60)
            if not ok:
                rejected.append(note)
                continue
            select = sel & (h[region] > max(p65 * 0.61, low))
            proper = close(select, 1.05 / s)
            contour = opening(proper, 0.79 / s)
            if contour.sum() < 30:
                continue
            tol = np.clip(0.038 * np.sqrt(size), 0.68, 1.34)
            for geom in vectorize(contour, g, (u0, v0), tol):
                if geom.area < 24:
                    continue
                rc = np.nonzero(select)
                xy = g.xy(rc[0] + v0, rc[1] + u0)
                use = sh.contains_xy(geom, *xy.T)
                if use.sum() < 10:
                    continue
                ll = (rc[0][use], rc[1][use])
                zv = z[region][ll]
                norm = up[region][ll]
                top = float(
                    np.percentile(zv[norm > 0.8] if sum(norm > 0.8) > 25 else zv, 46 if p65 < 30 else 58)
                )
                foot = d["terrain"][region][ll]
                bottom = float(np.percentile(foot, 24))
                if top - bottom < 2.8:
                    continue
                # Secondary roof heights are a separate surface of the same object, not a new building.
                caps = []
                raised = opening(
                    close(
                        select
                        & (z[region] > top + 1.28)
                        & (z[region] < top + 12.5)
                        & (up[region] > 0.48),
                        0.72 / s,
                    ),
                    0.67 / s,
                )
                for cap in contours(raised, g, (u0, v0), 0.65, 6):
                    if cap.area < max(6.5, 0.012 * geom.area) or cap.area > 0.54 * geom.area:
                        continue
                    for p in components(cap.intersection(geom.buffer(-0.16))):
                        if p.area < 6.5:
                            continue
                        pts = sh.contains_xy(p, *xy[use].T)
                        if pts.sum() < 9:
                            continue
                        high = float(np.percentile(zv[pts], 60))
                        if top + 1.15 < high < top + 12.5:
                            caps.append((p, high))
                label = d["buildings"][region][ll]
                keys, freq = np.unique(label[label > 0], return_counts=True)
                src = [int(key) for key, n0 in zip(keys, freq) if n0 > max(2, len(label) * 0.03)]
                candidates.append((geom, bottom, top, caps, dict(note, old_ids=src)))
            taken[region] |= m
            height_class[region][m] = level + 1
    return candidates, rejected


def build(s):
    g, d = base(s)
    cloud = dict(np.load(s.work / "cloud.npz"))
    e = s.evidence()
    candidates0, rej = candidates(g, d, cloud, s.config)
    accepted = []
    rows = []
    objs = []
    for p, b, t, roof, note in sorted(candidates0, key=lambda z: (-z[2], z[0].centroid.x)):
        poly = p
        for old in accepted:
            if p.intersects(old):
                poly = poly.difference(old)
        for geom in components(poly):
            if geom.area < 22:
                continue
            key = "B%03d" % (len(rows) + 1)
            xy = np.array(geom.centroid.coords[0])
            iscore = bool(g.value(d["core"], xy, False))
            mesh = solid(geom, b, t)
            parts = [mesh]
            levels = []
            for cap, high in roof:
                for p0 in components(cap.intersection(geom)):
                    if p0.area < 5:
                        continue
                    parts.append(solid(p0, t, high))
                    levels.append(dict(poly=sh.geometry.mapping(p0), z=high))
            m = tm.util.concatenate(parts)
            accepted.append(geom)
            baseinfo = dict(
                id=key,
                xy=xy,
                tile=tile_name(xy, s.config["tile_m"]),
                cat=1,
                foot=float(b),
                top=float(t),
                high=t - b,
                area=geom.area,
                caps=len(levels),
                holes=len(geom.interiors),
                in_core=iscore,
                uncertain=bool(note["support"] < 0.3 or note["seed"] < 0.17 or note["flat"] < 0.34),
                old_ids=note["old_ids"],
                support=note["support"],
            )
            objs.append((baseinfo, m.vertices, m.faces, None))
            rows.append(dict(**baseinfo, poly=sh.geometry.mapping(geom), upper=levels, detail=note))
    groupfile(s, "buildings", objs)
    save(s.work / "footprints.json", rows)
    save(s.work / "building_flags.json", rej)
    print(
        "accepted",
        len(rows),
        "wings",
        sum(r["caps"] for r in rows),
        "area",
        sum(r["area"] for r in rows),
        "holes",
        sum(r["holes"] for r in rows),
        "cores",
        len({k for r in rows for k in r["old_ids"]}),
        "deferred",
        len(rej),
    )
    col = (0.46 * np.array(e["colors"])[d["label"]] + 0.54 * 220).astype("u1")
    col[~d["valid"]] = 244
    fp = g.draw(accepted)
    col[fp] = [212, 43, 46]
    for z in rows:
        u0, v0 = g.rc(z["xy"])
        cv2.putText(
            col,
            z["id"][1:],
            (int(v0) - 12, int(u0) + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 245, 230),
            1,
            cv2.LINE_AA,
            True,
        )
    png(s.work / "mass.png", col[::-1])
    print("tall,mid,low", Counter(int(r["detail"]["level"]) for r in rows))
    print("heights", qtiles([r["high"] for r in rows]))


if __name__ == "__main__":
    build(Scene())
