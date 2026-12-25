"""Project the actual Blender template, not a rectangle. Split modelling views before fitting, separately score near-view masks."""

from collections import defaultdict
from functools import lru_cache

import cv2
import numpy as np
import shapely as sh
from scene import basefile, cars, data, load, obj, project, world
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


@lru_cache(None)
def candidates(s):
    dd = load(basefile("proposal_index.json"))
    meta = {q["key"]: q for q in dd}
    d, mp, dp, fs, a, inv, off = data(s)
    rows = defaultdict(list)
    for r in load(basefile("car_masks.json")):
        k = r["key"]
        if k not in cars(s):
            continue
        ref = meta[k]
        i = list(fs).index(r["name"])
        edge = np.array(r["outline"])
        if edge.min() < 1 or edge.max() > 334 or r["quality"] < 0.72:
            continue
        c = np.r_[ref["center"], ref["z"]]
        uv, z, ok = project(c[None] + off, fs[r["name"]])
        assert ok[0]
        mean = np.rint(uv[0])
        outline = mean + ((edge + 0.5) / 336 - 0.5) * r["size"]
        f = fs[r["name"]]
        centre = f[2] - off
        # support rays in projected pixel coordinates
        rows[k].append(
            dict(
                j=i,
                centre=centre,
                K=f[3] @ f[0],
                size=r["size"],
                mask=outline,
                origin=mean,
                score=r["quality"],
            )
        )
    return dict(rows)


@lru_cache(None)
def valid_views(s, k):
    V, F, M = obj(s, k)
    X = world(V, M)
    v = candidates(s).get(k, [])
    chosen = []
    for r in sorted(v, key=lambda x: x["j"]):
        uv = project_mask(X, r)
        pred = sh.MultiPoint(uv).convex_hull
        p = sh.MultiPoint(r["mask"]).convex_hull
        if pred.intersection(p).area < 0.34 * max(pred.area, p.area):
            continue
        chosen.append(r)
    return chosen


def split(s, k):
    a = valid_views(s, k)
    n = len(a)
    if n < 4:
        return [], a
    hold = [0, n - 1] if n >= 5 else [n - 1]
    return [v for j, v in enumerate(a) if j not in hold], [a[i] for i in hold]


def project_mask(X, r):
    p = (X - r["centre"]) @ r["K"].T
    return p[:, :2] / p[:, 2:]


def outline(s, k, M, x):
    V, F, _ = obj(s, k)
    uv = project_mask(world(V, M), x)
    f = np.rint(((uv - x["origin"]) / x["size"] + 0.5) * 336 - 0.5).astype("i")
    poly = np.rint(((x["mask"] - x["origin"]) / x["size"] + 0.5) * 336 - 0.5).astype("i")
    P = np.zeros((368, 368), "u1")
    Q = P.copy()
    cv2.fillPoly(P, [poly + 16], 1)
    for v in (f + 16)[F]:
        cv2.fillConvexPoly(Q, v, 1)
    return (P & Q).sum() / (P | Q).sum()


def iou(s, k, M, group="test"):
    a, b = split(s, k)
    return (
        {str(r["j"]): float(outline(s, k, M, r)) for r in b if group == "test"}
        if group == "test"
        else {str(r["j"]): float(outline(s, k, M, r)) for r in (a if group == "fit" else a + b)}
    )


def compare(s, k, M):
    old = obj(s, k)[2]
    return {m: dict(old=iou(s, k, old, m), new=iou(s, k, M, m)) for m in ("test", "fit")}


def move(M, u):
    dx, dy, dtheta = u[:3]
    A = M.copy()
    A[:2, 3] += np.array([dx, dy])
    A[:3, :3] = Rotation.from_euler("z", dtheta, degrees=True).as_matrix() @ M[:3, :3]
    if len(u) > 3:
        A[:3, :3] *= np.r_[u[3], u[4], 1.0]
    return A


def propose_xy(s, k, M, scale=False, xymax=0.21):
    fit, hold = split(s, k)
    if len(fit) < 3:
        return None
    obj(s, k)[2]
    V = obj(s, k)[0]
    v = V[ConvexHull(V).vertices]
    th = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    U = np.array([np.cos(th), np.sin(th)])
    target = np.asarray([(r["mask"] @ U).max(0) for r in fit])

    def loss(u):
        X = world(v, move(M, u))
        b = np.asarray([(project_mask(X, r) @ U).max(0) for r in fit])
        reg = [u[0] * 7, u[1] * 7, u[2] * 0.36]
        if scale:
            reg.extend([(u[3] - 1) * 32, (u[4] - 1) * 48])
        return np.r_[((b - target) / np.sqrt(len(b))).ravel(), reg]

    init = [0.0, 0.0, 0.0]
    box = [xymax, xymax, 4.0]
    if scale:
        init += [1.0, 1.0]
        box += [0.105, 0.05]
    opt = least_squares(
        loss,
        init,
        bounds=(np.array(init) - box, np.array(init) + box),
        loss="soft_l1",
        f_scale=1.1,
        max_nfev=90,
    )
    return opt.x
