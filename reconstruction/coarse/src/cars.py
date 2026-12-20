"""From training observations to a variable set of editable, linked, metric car objects.
The candidate IDs are only spatial hints. No named vehicle, coordinate override or fixed type count."""

from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from shapely.geometry import Polygon
from sklearn.cluster import DBSCAN

from common import Scene, base, ensure, read, save, sha


def rot(t):
    return np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])


def outline(xy, yaw, length, w, pad=0):
    return Polygon(
        np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        * [length * 0.5 + pad, w * 0.5 + pad]
        @ rot(np.deg2rad(yaw))
        + xy
    )


def consensus(obs):
    if len(obs) == 0:
        return []
    xy = np.array([r["xy"] for r in obs])
    labels = DBSCAN(eps=1.03, min_samples=2).fit_predict(xy) if len(obs) > 1 else np.array([-1])
    raw = defaultdict(list)
    for j, k in enumerate(labels):
        raw[int(k) if k >= 0 else -1 - j].append(j)
    out = []
    for ids in raw.values():
        todo = set(ids)
        while todo:
            a = np.array(sorted(todo))
            d = xy[a]
            neighbours = np.linalg.norm(d[:, None] - d[None, :], axis=2)
            ctr = d[np.argmax((neighbours <= 0.94).sum(1))]
            for _ in range(3):
                inside = np.linalg.norm(d - ctr, axis=1) < 1.12
                ctr = np.median(d[inside], axis=0)
            keep = a[inside]
            todo.difference_update(keep)
            best = {}
            for j in keep:
                r = obs[j]
                score = r["boxfill"] / (0.4 + np.linalg.norm(xy[j] - ctr))
                if r["frame"] not in best or best[r["frame"]][0] < score:
                    best[r["frame"]] = (score, j)
            idx = [q[1] for q in best.values()]
            rows = [obs[j] for j in idx]
            angles = np.deg2rad([r["axis"] for r in rows])
            weights = np.clip([r["length"] / r["width"] - 1 for r in rows], 0.2, 1.5)
            mean = np.average(np.exp(angles * 2j), weights=weights)
            yaw = np.angle(mean) / 2.0
            sel = np.abs((angles - yaw + np.pi * 0.5) % np.pi - np.pi * 0.5) < 0.5
            if sel.any():
                yaw += np.median(((angles - yaw + np.pi * 0.5) % np.pi - np.pi * 0.5)[sel])
            out.append(
                dict(
                    xy=np.median(xy[idx], 0),
                    yaw=float(yaw),
                    concentration=abs(mean),
                    n=len(idx),
                    ids=idx,
                    L=np.median([r["length"] for r in rows]),
                    W=np.median([r["width"] for r in rows]),
                )
            )
    return out


class Catalog:
    def __init__(self, s):
        self.choices = read(s.lib / "library.json")["choices"]
        self.models = {}
        self.hulls = {}
        for k, q in self.choices.items():
            p = s.lib / (k + ".npz")
            ensure(sha(p) == q["sha256"], "wrong template " + k)
            m = np.load(p)
            self.models[k] = {j: m[j] for j in ["v", "f", "contacts"]}
            v = m["v"] / q["dims"]
            v = v[abs(v[:, 1]) < 0.505]
            self.hulls[k] = v[ConvexHull(v).vertices]


def fit(g, d, cl, ob, cam, group, lib):
    xy = np.array(group["xy"])
    z0 = g.bilinear(d["terrain"], xy)[0]
    n = group["n"]
    init = group["yaw"]
    radius = 5
    rc = g.rc(xy)
    r, c = rc
    win = np.s_[max(r - radius, 0) : r + radius + 1, max(c - radius, 0) : c + radius + 1]
    q = g.xy(*np.indices(d["valid"][win].shape)) + [max(c - radius, 0) * g.s, max(r - radius, 0) * g.s]
    pt = (q - xy) @ rot(init).T
    centre = (abs(pt[..., 0]) <= 1.12) & (abs(pt[..., 1]) < 0.63)
    raw = cl["maxz"][win] - z0
    keep = (raw > 1.01) & (raw < 3.65) & centre & (cl["cnt"][win] >= 2)
    carIds = d["cars"][win][(abs(pt[..., 0]) < 2.7) & (abs(pt[..., 1]) < 1.36)]
    keys, count = np.unique(carIds[carIds > 0], return_counts=True)
    hint = int(keys[count.argmax()]) if len(keys) else 0
    roof = float(np.percentile(raw[keep], 70)) if keep.sum() >= 2 else None
    roofweight = float(min(1, keep.sum() / 7)) if roof else 0.0
    if roof and np.median(abs(raw[keep] - roof)) > 0.28:
        roofweight *= 0.3
    if n < 2 and (not hint or keep.sum() < 4):
        return None, "single"
    if n < 3 and not hint and roofweight < 0.2:
        return None, "weak"
    if n >= 2 and group["concentration"] < 0.46 and not hint:
        return None, "scattered"
    if not d["valid"][r, c] and not hint:
        return None, "missing"
    if d["height"][r, c] > 3.8 and (d["label"][r, c] == 1 or d["height"][r, c] > 16):
        return None, "elevated"
    rows = [ob[i] for i in group["ids"]]
    if len(rows) > 14:
        rows = sorted(rows, key=lambda k: (-k["boxfill"] - k["tilt"] * 0.45, k["frame"]))[:14]
    cameras = np.stack([cam[str(q["frame"])]["C"] for q in rows]) - [*xy, z0]
    axes = np.stack([np.cos(np.arange(12) * np.pi / 6), np.sin(np.arange(12) * np.pi / 6)])
    support = np.stack([((np.array(r["p"]) - xy) @ axes).max(0) for r in rows])
    err = np.median(abs(support - np.median(support, 0)), axis=1)
    wt = (
        np.clip(0.46 / (err + 0.08), 0.4, 1.1)[:, None]
        * np.array([np.clip(r["boxfill"], 0.5, 0.99) for r in rows])[:, None]
    )

    def trial(typ, sign):
        dims = np.array(lib.choices[typ]["dims"], float)
        vv = lib.hulls[typ]

        def predict(x):
            a, b, yaw, length, w, h = x
            pv = (vv[:, :2] * [length, w]) @ rot(yaw) * sign + [a, b]
            hz = vv[:, 2] * h
            v = (0.82 - hz[None, :]) / (cameras[:, 2, None] - hz[None, :])
            p = pv[None, :, :] + v[:, :, None] * (cameras[:, None, :2] - pv[None, :, :])
            return (p @ axes).max(1)

        nom = np.r_[0.0, 0.0, init, dims]

        def objective(x):
            offset = predict(x) - support
            offset *= np.where(offset > 0.24, 0.69, 1.0)
            p = (x - nom) / [0.6, 0.6, 0.145, 0.4, 0.13, 0.145] * 0.16
            return np.r_[
                (offset * wt).ravel() / np.sqrt(len(rows) * 12) * 3.55,
                p,
                (x[-1] - (roof or 0)) * 2.2 * roofweight,
            ]

        limits = np.r_[0.9, 0.9, 0.47, 0.19 * dims]
        ls = least_squares(
            objective,
            nom,
            bounds=(nom - limits, nom + limits),
            loss="soft_l1",
            f_scale=0.16,
            max_nfev=15,
            ftol=0.0003,
        )
        x = ls.x
        penalty = 0 if typ in ["suv", "sedan", "mpv"] else 0.025
        if typ in ["pickup", "flatbed", "box_truck"] and group["L"] < 5.1:
            penalty += 0.095
        if typ == "van" and roof and roof < 1.70:
            penalty += 0.05
        return dict(
            type=typ,
            sign=sign,
            cost=float(ls.cost + penalty),
            q=x,
            err=float(np.median(abs(predict(x) - support))),
        )

    candidates = []
    for kind, value in lib.choices.items():
        L, W, H = value["dims"]
        if L > max(group["L"] * 1.5, 4.65) or L < 0.57 * group["L"]:
            continue
        if kind in ("box_truck", "flatbed") and group["L"] < 4.95 and (roof or 0) < 2.2:
            continue
        if kind == "bus" and group["L"] < 7:
            continue
        candidates.extend(trial(kind, si) for si in (-1, 1))
    if not candidates:
        return None, "unmatched_template"
    candidates.sort(key=lambda r: r["cost"])
    b = candidates[0]
    typ = b["type"]
    nom = np.array(lib.choices[typ]["dims"])
    second = min((c["cost"] for c in candidates if c["type"] != typ), default=b["cost"])
    rev = min(c["cost"] for c in candidates if c["type"] == typ and c["sign"] != b["sign"])
    a = b["q"]
    xy = xy + a[:2]
    angle = (np.degrees(a[2]) + (180 if b["sign"] < 0 else 0)) % 360
    scale = 1 + np.clip(
        (a[3:] / nom - 1) * np.minimum([0.90, 0.70, 0.72], [n * 0.15, n * 0.1, 0.15 + roofweight]),
        -0.17,
        0.17,
    )
    dims = nom * scale
    tires = (lib.models[typ]["contacts"] * scale)[:, :2] @ rot(np.deg2rad(angle)) + xy
    floors = g.bilinear(d["terrain"], tires)
    A = np.c_[tires - xy, np.ones(len(tires))]
    slope = np.linalg.lstsq(A, floors, rcond=None)[0]
    if np.linalg.norm(slope[:2]) > 0.14:
        slope[:2] = 0.0
    gap = float(np.max(abs(A @ slope - floors)))
    if gap > 0.42 or b["err"] > 0.77:
        return None, "fit"
    w = float(
        (1 + np.log1p(n))
        * (1.0 + 0.36 * bool(hint) + 0.17 * roofweight)
        * group["concentration"]
        / (b["err"] + 0.15)
    )
    return dict(
        xy=xy,
        z=float(slope[2]),
        slope=slope[:2],
        yaw=angle,
        kind=typ,
        size=dims,
        scale=scale,
        roof=roof,
        gap=gap,
        views=[r["frame"] for r in rows],
        count=n,
        score=w,
        source_vehicle=hint,
        uncertain=bool(
            n < 4 or second - b["cost"] < 0.025 or b["err"] > 0.29 or not roof or roofweight < 0.3
        ),
        direction_uncertain=bool(n < 4 or rev - b["cost"] < 0.028),
        error=b["err"],
    ), None


def detect(s):
    g, d = base(s)
    cl = {k: v for k, v in np.load(s.work / "cloud.npz").items() if k in ("maxz", "cnt")}
    cam = read(s.work / "train.json")
    obs = read(s.work / "mask_observations.json")
    groups = consensus(obs)
    lib = Catalog(s) if groups else None
    out = []
    bad = Counter()
    for i, grp in enumerate(sorted(groups, key=lambda x: -x["n"])):
        q, issue = fit(g, d, cl, obs, cam, grp, lib)
        if issue:
            bad[issue] += 1
        else:
            out.append(q)
        if i % 50 == 0 and i < 500:
            print("fitting", i, "kept", len(out), dict(bad))
    print("fitted", len(out), dict(Counter(a["kind"] for a in out)), bad)
    save(s.work / "car_solutions.json", dict(groups=len(groups), candidates=out, exclusions=bad))


if __name__ == "__main__":
    detect(Scene())
