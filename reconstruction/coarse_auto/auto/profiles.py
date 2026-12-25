"""Bounded piecewise planes with three rotations of the metre grid and a paired normal-guided fallback."""

from collections import Counter
from functools import lru_cache

import numpy as np
import shapely as sh
from scene import boxcells, data, dest, dump, fused_cloud, load, site, xy
from scipy import sparse as sp
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

s = site
p = dest(s)
cr = load(p / "roof_trials.json")
sr = load(p / "lowrise_screen.json")


@lru_cache(1)
def dataset():
    X, c, _ = fused_cloud(s)
    return X, cKDTree(X[:, :2]), dict(np.load(p / "roof_split.npz"))


def poly(k):
    return sh.from_geojson(data(s)[5][k]["polygon"])


def fold(x):
    b = np.floor(x[:, :2]).astype(int)
    return (b[:, 0] + 2 * b[:, 1]) % 3


@lru_cache(55)
def sample(k):
    X, tr, old = dataset()
    P = poly(k)
    r = cr[k]
    u = old[k + "_U"]
    h = old[k + "_test"]
    assert np.array_equal(fold(u) == 0, h)
    a = X[
        tr.query_ball_point(
            P.centroid.coords[0], np.linalg.norm(np.ptp(np.array(P.exterior.coords), 0))
        )
    ]
    a = a[
        (a[:, 2] > r["bottom"] + 1.65)
        & (a[:, 2] < r["baseline"] + 1.5)
        & sh.contains_xy(P.buffer(-0.19), *a[:, :2].T)
    ]
    b = np.floor(a[:, :2] * 4).astype(int)
    order = np.lexsort((a[:, 2], b[:, 1], b[:, 0]))
    B = a[order]
    bb = b[order]
    i = np.r_[0, np.where(np.any(np.diff(bb, axis=0), 1))[0] + 1]
    n = np.diff(np.r_[i, len(B)])
    j = i + (n - 1) // 2
    used = np.floor(u[:, :2] * 4) @ np.array([1, 10000])
    num = bb[i] @ np.array([1, 10000])
    extra = B[j[(~np.isin(num, used)) & (n >= 2)]]
    assert (extra[:, 2] <= r["baseline"] - 1.85 + 1e-6).all()
    return np.vstack([u, extra]), len(u)


def frame(k, X):
    # Weighted local normal directions modulo 90 degrees. Do not tune the frame to the validation set.
    tr = cKDTree(X[:, :2])
    X[:, 2]
    ds, tr0 = tr.query(X[:, :2], k=min(12, len(X)))
    u = X[tr0] - X[:, None]
    Y = u[:, :, :2]
    R = Y.transpose(0, 2, 1)
    g = np.linalg.solve(R @ Y + np.eye(2)[None] * 0.001, (R @ u[:, :, 2, None]))[:, :, 0]
    n = np.linalg.norm(g, axis=1)
    err = np.median(abs(u[:, :, 2] - (Y * g[:, None]).sum(2)), axis=1)
    good = (err < 0.08) & (n > 0.13) & (n < 0.7)
    w = np.where(good, np.minimum(0.4, n) / (err + 0.025), 0)
    theta = np.angle(np.sum(np.exp(4j * np.arctan2(*g[:, ::-1].T)) * w)) / 4
    return np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])


def design(x, q):
    a = (x @ q["R"] - q["lo"]) / q["step"]
    i = np.floor(a).astype(int)
    w, h = q["shape"]
    i = np.clip(i, [0, 0], [w - 2, h - 2])
    f = a - i
    m0 = f[:, 0] >= f[:, 1]
    m = np.where(m0, 1, w)
    j = i @ [1, w]
    I = np.stack([j, j + m, j + w + 1], 1)
    V = f.min(1)
    U = f.max(1)
    weights = np.stack([1 - U, U - V, V], 1)
    return sp.csr_matrix(
        (weights.ravel(), I.ravel(), np.arange(len(x) + 1) * 3), shape=(len(x), w * h)
    )


def smoothgrid(k, X, step=0.62, *, use_normals=False):
    R = frame(k, X)
    P = poly(k)
    pt = np.array(P.exterior.coords) @ R
    lo = pt.min(0) - step * 1.24
    w, h = np.ceil((pt.max(0) - lo) / step).astype(int) + 2
    q = dict(step=step, lo=lo, R=R, shape=(w, h))
    A = design(X[:, :2], q)
    z = X[:, 2]
    centre = np.median(z)
    offset = np.arange(w * h).reshape(h, w)

    def diff(a):
        return sp.csr_matrix((np.ones(a.size), (np.arange(a.size), a.flatten())), (a.size, w * h))

    d1 = lambda a: diff(a[1:]) - diff(a[:-1])
    d2 = lambda a: diff(a[2:]) - 2 * diff(a[1:-1]) + diff(a[:-2])
    D = sp.vstack([d2(offset), d2(offset.T)]).tocsr()
    B = (
        diff(offset[1:, 1:])
        - diff(offset[1:, :-1])
        - diff(offset[:-1, 1:])
        + diff(offset[:-1, :-1])
    )
    E = sp.vstack([d1(offset), d1(offset.T)]).tocsr()
    if use_normals:
        beta, weight = normals(X)
        gr = weight > 0.0
        # Match only normals of well-supported local planes. Near a crease omit the normal penalty.
        P0 = X[gr, :2]
        DX = (design(P0 + R[:, 0] * 0.185, q) - design(P0 - R[:, 0] * 0.185, q)) / 0.37
        DY = (design(P0 + R[:, 1] * 0.185, q) - design(P0 - R[:, 1] * 0.185, q)) / 0.37
        goal = beta[gr] @ R
        A0 = sp.vstack([A, D, B, DX, DY, E]).tocsr()
        W = np.r_[
            np.ones(len(X)),
            np.full(D.shape[0], 0.31 * step / 0.62),
            np.full(B.shape[0], 0.38 * step / 0.62),
            np.tile(0.21 * weight[gr], 2),
            np.full(E.shape[0], 0.014),
        ]
        eps = np.r_[
            np.full(len(X), 0.051),
            np.full(D.shape[0] + B.shape[0], 0.006),
            np.full(len(P0) * 2, 0.06),
            np.full(E.shape[0], 0.08),
        ]
        b = np.r_[
            z - centre, np.zeros(D.shape[0] + B.shape[0]), goal.T.ravel(), np.zeros(E.shape[0])
        ]
    else:
        A0 = sp.vstack([A, D, B, E]).tocsr()
        W = np.r_[
            np.ones(len(X)),
            np.full(D.shape[0], 0.31 * step / 0.62),
            np.full(B.shape[0], 0.38 * step / 0.62),
            np.full(E.shape[0], 0.014),
        ]
        eps = np.r_[
            np.full(len(X), 0.051),
            np.full(D.shape[0] + B.shape[0], 0.006),
            np.full(E.shape[0], 0.08),
        ]
        b = np.r_[z - centre, np.zeros(A0.shape[0] - len(z))]
    reg = sp.identity(w * h) * 0.00004

    def at(i):
        return diff(i)

    l = at(offset[:-1, :-1])
    r = at(offset[:-1, 1:])
    u = at(offset[1:, :-1])
    b1 = at(offset[1:, 1:])
    Gx = sp.vstack([r - l, b1 - u]).tocsr() / step
    Gy = sp.vstack([b1 - r, u - l]).tocsr() / step
    y = np.zeros(w * h)
    for t in range(30):
        if t == 0:
            ww = W.copy()
        else:
            miss = abs(A0 @ y - b)
            ww = W / np.hypot(miss, eps)
            # Protect the domain edge from narrow spikes and unbounded extrapolation.
            ww[-E.shape[0] :] += (
                0.11
                + np.maximum(0.0, 1.0 - 1.0 * step / np.maximum(0.001, miss[-E.shape[0] :])) * 4.0
            )
        Aw = A0.T.multiply(ww).tocsr()
        K = Aw @ A0 + reg
        R0 = Aw @ b
        if t > 1:
            x0 = Gx @ y
            y0 = Gy @ y
            gr0 = np.hypot(x0, y0)
            hi = np.where(gr0 > 0.76)[0]
            if len(hi):
                H = Gx[hi].multiply((x0[hi] / gr0[hi])[:, None]) + Gy[hi].multiply(
                    (y0[hi] / gr0[hi])[:, None]
                )
                g = min(55.0, 1.1 * t**1.45)
                K = K + g * (H.T @ H)
                R0 = R0 + g * (H.T @ np.full(len(hi), 0.755))
        rec = spsolve(K, R0)
        if t > 1:
            rec = 0.7 * rec + 0.3 * y
        y = rec
    q["z"] = y + centre
    return q


def height(q, x):
    return design(np.atleast_2d(x)[:, :2], q) @ q["z"]


@lru_cache(1)
def table():
    a = np.load(p / "views.npz")["stats"]
    return (a[:, 0].astype(int), a[:, 1].astype(int), a[:, 2], a[:, 3])


def camera(k, fn):
    r = cr[k]
    P = poly(k)
    view, idx, stats, za = table()
    W = data(s)[4]["src"].shape[1]
    c0 = boxcells(P, data(s)[4]["src"].shape)
    ok = sh.contains_xy(P.buffer(-0.45), *xy(c0, W).T)
    low = max(r["bottom"] + 1.65, r["baseline"] - 1.85)
    rr = np.isin(idx, c0[ok]) & (stats >= 4) & (za > low) & (za < r["baseline"] + 1.5)
    Q = xy(idx[rr], W)
    Z = za[rr]
    j = view[rr]
    g = abs(Z - fn(Q))
    e0 = abs(Z - r["baseline"])
    return [
        (i, np.median(e0[j == i]), np.median(g[j == i]))
        for i, num in Counter(j).items()
        if num >= 12
    ]


def slope_test(Q, X):
    height(Q, X)
    grad = np.stack(
        [
            (height(Q, X[:, :2] + 0.10 * t) - height(Q, X[:, :2] - 0.10 * t)) / 0.20
            for t in np.eye(2)
        ],
        1,
    )
    n = np.linalg.norm(grad, axis=1)
    sg = grad @ Q["R"]
    both = max(min((g > 0.155).mean(), (g < -0.155).mean()) for g in sg.T)
    single = np.linalg.norm(np.median(grad, 0))
    return dict(two=both, one=single, grade=np.percentile(n, [25, 50, 95, 99, 100]))


def normals(X):
    tree = cKDTree(X[:, :2])
    ds, ids = tree.query(X[:, :2], k=min(11, len(X)))
    V = X[ids] - X[:, None]
    H = V[:, :, :2]
    z = V[:, :, 2]
    r0 = np.exp(-(ds**2) / (0.52**2))
    w = r0
    for i in range(5):
        M = H.transpose(0, 2, 1) * w[:, None, :]
        beta = np.linalg.solve(M @ H + np.eye(2)[None] * 0.0001, (M @ z[:, :, None]))[:, :, 0]
        res = np.abs(z - (H @ beta[:, :, None])[:, :, 0])
        w = r0 / (1 + (res / 0.045) ** 2)
    # At least two well-spread directions. Avoid the derivative bias of the anchor itself.
    H0 = H - np.mean(H, axis=1)[:, None, :]
    curv = np.linalg.eigvalsh((H0.transpose(0, 2, 1) * w[:, None, :]) @ H0)[:, 0]
    reliable = (
        (curv > 0.12)
        & (np.median(res, axis=1) < 0.040)
        & (np.linalg.norm(beta, axis=1) < 0.80)
        & (ds[:, -1] < 1.1)
    )
    return beta, reliable * np.minimum(1.0, curv / 0.25)


def advised(k, X, step=0.62):
    return smoothgrid(k, X, step, use_normals=True)


def evaluate(k, fold0=0, step=0.62, solver=smoothgrid):
    r = cr[k]
    P = poly(k)
    u, N = sample(k)
    hold = fold(u) == fold0
    train = u[~hold]
    Q = solver(k, train, step)
    err = abs(height(Q, u) - u[:, 2])
    a = hold & (np.arange(len(u)) < N)
    t = np.percentile(err[a], [50, 90])
    tr = np.percentile(err[~hold], [50, 90])
    t2 = np.percentile(err[hold], [50, 90])
    y0 = u[a, 2]
    ref = np.percentile(abs(y0 - r["baseline"]), [50, 90])
    offs = np.median(abs(y0 - np.median(u[:N][~hold[:N], 2])))
    if fold0 == 0:
        assert np.allclose(ref, r["scores"]["old"]["test"])
        assert abs(r["scores"]["offset"]["test"][0] - offs) < 1e-6
    slope = slope_test(Q, train)
    H = camera(k, lambda x: height(Q, x))
    agree = sum(v > y + 0.035 for _, v, y in H)
    g = np.array(sh.segmentize(P.exterior, 0.11).coords)
    z = np.r_[height(Q, g), height(Q, u)]
    # Use the same original test, with extra safety checks for the regularized mesh.
    checks = [
        (
            slope["two"] >= 0.20 or 0.09 < slope["one"] < 0.55 and slope["grade"][1] < 0.55,
            "gradient",
        ),
        (min(z) >= r["bottom"] + 1.60 and max(z) < r["baseline"] + 1.50, "clearance"),
        (t[0] <= 0.125 and t[1] <= 0.30, "holdout fit"),
        (t[0] <= ref[0] - 0.075 and t[0] <= 0.73 * offs and t[1] <= ref[1] - 0.07, "gain"),
        (len(H) >= 5 and agree >= 0.7 * len(H), "depth agreement"),
        (sr[k]["behind_m"] < 0.6, "wall conflict"),
        (r["covered"] > 0.52, "coverage"),
        (t2[0] <= 0.125 and t2[1] <= 0.30, "lower bins"),
        (slope["grade"][3] < 0.90, "steep"),
    ]
    reject = [v for condition, v in checks if not condition]
    return Q, dict(
        train=tr,
        test=t,
        test_all=t2,
        test_n=a.sum(),
        test_n_all=hold.sum(),
        N=N,
        extra=len(u) - N,
        reference=ref,
        offset=offs,
        slopes=slope,
        depth=H,
        agree=agree,
        zspan=[min(z), max(z)],
        reject=reject,
        ok=not reject,
    )


def fit_one(k):
    r = cr[k]
    if r["accepted"]:
        return k, dict(admitted=True, method=r["chosen"], model=r["model"][r["chosen"]])
    if "model" not in r:
        return k, dict(admitted=False, reason=r["screen"])
    report = {}
    for method, step, solver in [
        ("bounded", 0.62, smoothgrid),
        ("fine", 0.43, smoothgrid),
        ("normals", 0.43, advised),
    ]:
        trial = []
        candidate = None
        for i in range(3):
            q, a = evaluate(k, i, step, solver)
            trial.append(a)
            if not i:
                candidate = q
            if not a["ok"]:
                break
        report[method] = trial
        if all(t["ok"] for t in trial) and method in ("bounded", "normals"):
            return k, dict(admitted=True, method=method, model=candidate, report=report)
        if method == "fine" and not all(t["ok"] for t in trial):
            break
    return k, dict(admitted=False, report=report)


if __name__ == "__main__":
    import multiprocessing as mp

    if cr:
        dataset()
        table()
        with mp.get_context("fork").Pool(min(4, len(cr))) as pool:
            out = dict(pool.imap(fit_one, sorted(cr)))
    else:
        out = {}
    print(
        "ROOFS",
        Counter(t.get("method") for t in out.values()),
        [k for k, q in out.items() if q["admitted"]],
    )
    dump("profiles.json", out)
