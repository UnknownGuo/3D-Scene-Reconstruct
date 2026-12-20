"""Crown groups use measured angular extents, local vertical distributions and occupied voxels.
Stem positions are proxies; the measured base is not evidence of an observed trunk."""

import math
from collections import Counter

import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage import find_objects
from scipy.spatial import cKDTree

from cars import outline
from common import Scene, base, groupfile, qtiles, read, save, tile_name


def loft(v, parts):
    h, n, _ = v.shape
    row = np.arange((h - 1) * n)
    a = row
    b = (a // n) * n + (a + 1) % n
    faces = np.vstack((np.c_[a, b, b + n], np.c_[a, b + n, a + n]))
    # All crown radii surround the local axis, so cap from the axis (not a fan from the perimeter).
    end = (h - 1) * n
    u = np.arange(n)
    t = (u + 1) % n
    centers = [v[0].mean(0), v[-1].mean(0)]
    return (
        np.vstack([v.reshape(-1, 3), centers]),
        np.vstack(
            [faces, np.c_[u, np.full(n, h * n), t], np.c_[u + end, t + end, np.full(n, h * n + 1)]]
        ).astype("i"),
        np.r_[np.repeat(parts, n), parts[0], parts[-1]].astype("u1"),
    )


def tube(path, radii, parts, n=7, phi=0):
    path = np.asarray(path)
    ang = np.arange(n) * (2 * np.pi / n) + phi
    axis = np.gradient(path, axis=0)
    axis /= np.linalg.norm(axis, axis=1)[:, None]
    u = np.cross(np.broadcast_to([0.0, 1.0, 0.0], axis.shape), axis)
    u /= np.maximum(1.0e-8, np.linalg.norm(u, axis=1)[:, None])
    v = np.cross(axis, u)
    ring = np.cos(ang)[None, :, None] * u[:, None, :] + np.sin(ang)[None, :, None] * v[:, None, :]
    radius = np.asarray(radii)[:, None] * (
        1 + np.array([0.12] + [0.032] * (len(path) - 1))[:, None] * np.cos(3 * ang[None, :] + phi)
    )
    return loft(path[:, None] + radius[..., None] * ring, parts)


def combine(items):
    vs = []
    fs = []
    tags = []
    offset = 0
    for v, f, t in items:
        vs.append(v)
        fs.append(f + offset)
        tags.append(t)
        offset += len(v)
    return np.vstack(vs), np.vstack(fs), np.concatenate(tags)


def partition(xy, weights, sz):
    # Split broad or elongated crown groups into a few locally supported lobes.
    k = max(1, min(16, math.ceil(sz / 86.0), len(xy) // 19))
    if k == 1:
        return np.zeros(len(xy), "i")
    centers = [xy[np.argmax(weights)]]
    for _ in range(1, k):
        d = cKDTree(centers).query(xy)[0]
        score = d * (0.48 + np.clip(weights, 0, 3) / 4.0)
        centers.append(xy[np.argmax(score)])
    c = np.array(centers)
    for _ in range(6):
        ind = cKDTree(c).query(xy)[1]
        for j in range(k):
            q = ind == j
            if q.any():
                c[j] = np.average(xy[q], weights=0.25 + weights[q], axis=0)
    return ind


def closed_profile(d, ang, z, low, high, n):
    bins = np.floor((ang * n / (2 * np.pi) + 0.5) % n).astype("i")
    # Angular quantiles retain asymmetric spread and measured differences in crown thickness.
    rad = np.zeros(n)
    bottom = np.zeros(n)
    top = np.zeros(n)
    present = np.zeros(n, bool)
    for j in range(n):
        m = bins == j
        if m.sum() < 3:
            continue
        rad[j] = np.percentile(d[m], 94)
        bottom[j], top[j] = np.percentile(z[m], [6, 96])
        present[j] = True
    if present.sum() < max(3, n // 4):
        return

    def interp(x, sig):
        y = np.interp(np.arange(n), np.where(present)[0], x[present], period=n)
        return ndi.gaussian_filter1d(y, sig, mode="wrap")

    radius = np.clip(interp(rad, 0.63) + 0.12, 0.46, 10.8)
    z1 = low * 0.52 + 0.48 * interp(bottom, 0.91)
    z2 = high * 0.51 + 0.49 * interp(top, 0.91)
    return radius, z1, np.maximum(z1 + 0.42, z2)


def create_lobe(g, xyp, pts, terrain, can_land, grade, back, nearest_car, canopy_z, uv, zone_id):
    xy = g.xy(*xyp.T)
    if len(pts) < 23 or len(xy) < 8:
        return None
    centre = xy.mean(0)
    soil = can_land[tuple(xyp.T)]
    bias = np.linalg.norm(xy - centre, axis=1)
    score = 0.56 * uv - 0.83 * bias + 0.075 * canopy_z
    if soil.any():
        j = np.argmax(np.where(soil, score, -np.inf))
        ground = True
    else:
        ok = ~nearest_car[tuple(xyp.T)]
        if not ok.any():
            return None
        j = np.argmax(np.where(ok, score, -np.inf))
        ground = False
    root = xy[j]
    z0 = float(terrain[tuple(xyp[j])]) if ground else float(grade[tuple(xyp[j])])
    z = pts[:, 2] - z0
    keep = (z > 1.18) & (z < 22.5)
    if keep.sum() < 20:
        return None
    pts = pts[keep]
    z = z[keep]
    lo, hi = np.percentile(z, [3, 97.5])
    if hi < 2.72:
        return None
    low = max(0.95, min(lo, hi - max(1.25, 0.32 * hi)))
    origin = centre * 0.46 + root * 0.54
    e = pts[:, :2] - origin
    n = 14
    prof = closed_profile(np.linalg.norm(e, axis=1), np.arctan2(e[:, 1], e[:, 0]), z, low, hi, n)
    if prof is None:
        return None
    radius, z1, z2 = prof
    z1 = np.clip(z1, 1.0, hi - 0.85)
    z2 = np.clip(z2, z1 + 0.69, hi + 0.37)
    ang = np.arange(n) * 2 * np.pi / n
    dr = np.stack([np.cos(ang), np.sin(ang)], 1)
    # Trim angular extent against existing building footprints without growing into missing terrain.
    rtest = np.arange(0.25, radius.max() + 0.3, 0.22)
    test = origin + dr[:, None, :] * rtest[None, :, None]
    fail = g.value(back, test, True)
    limit = np.min(np.where(fail, rtest[None, :], 1e3), axis=1)
    radius = np.minimum(radius, np.maximum(0.30, limit - 0.14))
    if np.median(radius) < 0.67:
        return None
    rings = []
    for scale, t in [(0.38, 0), (0.82, 0.18), (1.0, 0.45), (0.90, 0.7), (0.62, 0.9), (0.19, 1.0)]:
        rel = z1 + (z2 - z1) * t
        if t == 0:
            rel = rel * 0.55 + low * 0.45
        if t == 1:
            rel = rel * 0.45 + hi * 0.55
        rings.append(np.c_[origin + (radius * scale)[:, None] * dr, z0 + rel])
    body = loft(np.array(rings), [0] * len(rings))
    # Stem flares at the ground and continues inside the crown. Two primary branches end in supported sectors.
    base = np.r_[root, z0]
    r = np.clip(0.045 + 0.0085 * hi + 0.012 * np.median(radius), 0.073, 0.235)
    stem_high = np.percentile(z1 + (z2 - z1) * 0.38, 58)
    stem_high = np.clip(stem_high, 1.3, hi - 0.18)
    crown = np.r_[origin, z0 + stem_high]
    tilt = crown - base
    main = tube(
        [base, base + np.array([0, 0, 0.19]), base + tilt * 0.54, crown],
        [r * 1.76, r * 1.12, r * 0.89, r * 0.56],
        [1, 1, 2, 2],
        8,
        np.arctan2(*dr[np.argmax(radius)]),
    )
    k = int(np.argmax(radius))
    other = (k + n // 2 + int(np.argmax(np.roll(radius, -k - n // 2 + 1)[:3])) - 1) % n
    branches = []
    for j in (k, other):
        start = base + tilt * 0.57
        finish = np.r_[origin + dr[j] * (0.50 * radius[j]), z0 + z1[j] + (z2[j] - z1[j]) * 0.44]
        branches.append(tube([start, finish], [r * 0.59, r * 0.31], [3, 3], 6, ang[j]))
    m = combine([body, main, *branches])
    record = dict(
        xy=root,
        z=z0,
        on_floor=ground,
        support="projected" if ground else "estimated",
        low=float(low),
        high=hi,
        measured_low=lo,
        reach=radius.max(),
        points=len(pts),
    )
    return m, record


def run(s):
    g, d = base(s)
    a = dict(np.load(s.work / "zones.npz"))
    zones = a["zones"]
    leaf = np.load(s.work / "leaf.npz")
    ip = leaf["ip"]
    p = leaf["p"]
    sur = np.load(s.work / "ground.npz")
    z = np.load(s.work / "floor.npz")["z"]
    cat = sur["cat"]
    grade = sur["grade"]
    vehicle = [
        outline(x["xy"], x["yaw"], *x["size"][:2], pad=0.26) for x in read(s.work / "vehicles.json")
    ]
    car = g.draw(vehicle)
    can_land = np.isfinite(z) & ~car & (cat != 6)
    back = sur["building"] | ~d["valid"]
    sectors = find_objects(zones)
    out = []
    flags = Counter()
    mapping = np.zeros_like(zones)
    for i, sl in enumerate(sectors, 1):
        if sl is None:
            continue
        index = a["order"][a["end"][i - 1] : a["end"][i]]
        pts = p[index]
        xyp = np.array(np.where(zones[sl] == i)).T + [sl[0].start, sl[1].start]
        sel = tuple(xyp.T)
        area = len(xyp) * g.s**2
        if len(pts) < 35 or area < 4.5:
            flags["sparse"] += 1
            continue
        leaf_height = pts[:, 2] - grade.ravel()[ip[index]]
        if np.percentile(leaf_height, 95) < 2.74:
            flags["too_low"] += 1
            continue
        # Very thin, tall strips without woody labels are often tinted edges of a facade.
        woody = float((d["label"][sel] == 3).mean())
        low, high = np.percentile(leaf_height, [3, 98])
        if (high - low < 0.62 and woody < 0.12) or (
            high > 15.5 and woody < 0.08 and np.median(leaf_height) > 9.75
        ):
            flags["uniform_or_high"] += 1
            continue
        distance = a["distance"][sel]
        height = a["height"][sel]
        labels = partition(g.xy(*sel), distance, area)
        mapping[sel] = labels
        px = mapping.ravel()[ip[index]]
        items = []
        parts = []
        for j in range(labels.max() + 1):
            pick = labels == j
            if not pick.any():
                continue
            res = create_lobe(
                g,
                xyp[pick],
                pts[px == j],
                z,
                can_land,
                grade,
                back,
                car,
                height[pick],
                distance[pick],
                i,
            )
            if res:
                items.append(res[0])
                parts.append(res[1])
        if not items:
            flags["no_crown"] += 1
            continue
        v, f, tag = combine(items)
        # Count 0.5 m occupied voxels per relative height band. This is not a physical leaf density.
        step = 0.5
        quant = np.floor((pts - pts.min(0)) / step).astype("i4")
        cells = quant[:, 0].astype("i8") * 2**32 + quant[:, 1] * 65536 + quant[:, 2]
        _, first = np.unique(cells, return_index=True)
        bins = np.clip(4 * (leaf_height[first] - low) / max(high - low, 0.01), 0, 3.999).astype("i")
        profile = np.bincount(bins, minlength=4)
        dens = min(1.0, len(first) * step**3 / (max(area, 1.0) * max(float(high - low), step)))
        q = parts[0]["xy"] if len(parts) == 1 else np.mean([t["xy"] for t in parts], 0)
        ground = sum(int(t["on_floor"]) for t in parts)
        uncertain = bool(ground < len(parts) or woody < 0.04 or len(pts) < area * 6 or high - low < 1.0)
        rec = dict(
            id="T%04d" % (len(out) + 1),
            cat=3,
            xy=q,
            tile=tile_name(q, s.config["tile_m"]),
            in_core=bool(g.value(d["core"], q, False)),
            zone=i,
            stems=parts,
            stem_count=len(parts),
            grounded=ground,
            low=float(low),
            high=float(high),
            thickness=float(high - low),
            points=len(pts),
            support=woody,
            area=area,
            proxy=dens,
            profile=profile,
            voxel=step,
            uncertain=uncertain,
        )
        out.append((rec, v, f, tag))
        if i % 400 == 0:
            print("processed", i, "groups")
    groupfile(s, "trees", out)
    save(s.work / "tree_flags.json", dict(flags))
    print("reasons", flags)
    for k in ("stem_count", "grounded", "points", "area", "uncertain", "in_core"):
        print(k, sum(a[0][k] for a in out))
    print("lobe sizes", qtiles([r[0]["high"] for r in out]))


if __name__ == "__main__":
    run(Scene())
