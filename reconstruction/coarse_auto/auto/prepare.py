"""Build per-frame depth witnesses at full registered block coverage; never run MVS."""

import numpy as np
from scene import (
    cells,
    data,
    depth,
    dest,
    dets,
    file,
    fused_cloud,
    inputs,
    job,
    masks,
    sha,
    site,
    xy,
)


def ordergap(c, z, ncells, limit=0.18):
    order = np.lexsort((z, c))
    Z = z[order]
    C = c[order]
    count = np.bincount(C, minlength=ncells)
    end = count.cumsum()
    i = np.where((np.diff(Z) > limit) & (np.diff(C) == 0))[0] + 1
    cell = C[i]
    n = count[cell]
    good = np.minimum(end[cell] - i, i - end[cell] + n) >= np.maximum(2, 0.15 * n)
    mask = np.zeros(ncells, bool)
    mask[cell[good]] = True
    return mask


def group(f, pix, Z):
    c = f
    idx = np.lexsort((Z, c))
    C = c[idx]
    n0 = np.r_[0, 1 + np.flatnonzero(np.diff(C))]
    n = np.diff(np.r_[n0, len(C)])
    z = Z[idx]
    med = (z[n0 + (n - 1) // 2] + z[n0 + n // 2]) * 0.5
    m = pix[idx]

    def avg(t):
        return np.add.reduceat(t.astype("d"), n0) / n

    return (
        C[n0],
        n,
        med,
        avg((m & 64) > 0),
        avg((m & 2) > 0),
        avg((m & 125) > 0),
        avg((m & 1) > 0),
        avg((m & 32) > 0),
    )


def prep(s):
    des = dest(s)
    g, p, a0 = inputs(s)
    d, mp, dp, fs, a, inv, o = data(s)
    H, W = a["src"].shape
    N = H * W
    X, c, idx = fused_cloud(s)
    split = ordergap(c, X[:, 2], N)
    zmin = min(-10.0, np.floor(np.nanmin(a["h"]) - 3))
    zmax = max(25.0, np.ceil(np.nanmax(a["h"]) + 3))
    print("terrain depth range", s, zmin, zmax)
    rows = []
    for j, (n, f) in enumerate(fs.items()):
        R, t, C, K, w, h = f
        fp = file(job["frames"][j]["depth"])
        assert sha(fp) == job["files"][job["frames"][j]["depth"]]
        D = depth(fp)
        M = masks(D.shape, dets(s, n, "new"), False)
        assert M.shape == (h, w)
        Y, U = np.where(D > 0)
        z = D[Y, U]
        A = np.c_[U, Y, np.ones(len(z))] @ np.linalg.inv(K).T @ R
        pos = (C - o) + A * z[:, None]
        take = (
            (pos[:, 0] >= 0)
            & (pos[:, 0] < W * 0.5)
            & (pos[:, 1] >= 0)
            & (pos[:, 1] < H * 0.5)
            & (pos[:, 2] > zmin)
            & (pos[:, 2] < zmax)
        )
        pp = pos[take]
        if len(pp):
            v = group(cells(pp, W), M[Y[take], U[take]], pp[:, 2].astype("f"))
            rows.append(np.column_stack([np.full(len(v[0]), j), *v]).astype("f"))
        if j % 30 == 0:
            print(s, j, len(z), flush=True)
    r = np.concatenate(rows)
    np.savez_compressed(des / "views.npz", stats=r)
    j, c0, n, z, car, hard, other, building, water = r.T
    j = j.astype(int)
    c0 = c0.astype(int)
    good = n >= 3

    def count(m):
        return np.bincount(c0[m], minlength=N).astype("i2")

    nf = count(good)
    vh = count(good & (car >= 0.5))
    agree = good & (abs(z - p["z"].ravel()[c0]) <= 0.12)
    support = count(agree)
    cam = np.array([f[2] - o for f in fs.values()])
    delta = cam[j, :2] - xy(c0, W)
    angle = np.arctan2(delta[:, 1], delta[:, 0])
    bits = np.zeros(N, "u2")
    np.bitwise_or.at(
        bits,
        c0[agree],
        (1 << np.floor((angle[agree] + np.pi) * 4 / np.pi).astype(int).clip(0, 7)).astype("u2"),
    )
    az = sum((bits >> i) & 1 for i in range(8))
    modes = ordergap(c0[good], z[good], N)
    obs = a["src"] == 1
    veh = (vh >= 2) & (2 * vh > nf)
    bad = split | modes | veh | ((g["num"].ravel() < 2) & (support < 3))
    masks0 = dict(
        split=split,
        modes=modes,
        veh=veh,
        car=vh,
        views=nf,
        support=support,
        az=az,
        bad=bad,
        deep_hard=count(agree & (hard >= 0.5) & (other < 0.3)),
        softclash=count(agree & (other >= 0.5)),
        house=count(good & (building > 0.5)),
        water=count(good & (water > 0.5)),
    )
    np.savez_compressed(des / "guards.npz", **{k: v.reshape(H, W) for k, v in masks0.items()})
    print(
        "done",
        s,
        len(r),
        [(k, int((obs & v.reshape(H, W).astype(bool)).sum())) for k, v in masks0.items()],
        flush=True,
    )


if __name__ == "__main__":
    prep(site)
