"""Recover a partially occupied footprint from the same registered modeling depths.
A depth cluster over an occupied cell is never automatically treated as ground.
Fitted repairs remain display-only. The original returns and quarantine reasons are retained.
"""

import numpy as np
import shapely as sh
from scene import cars, data, dump, hitcells, quant, shell, site, xy
from scipy.spatial import cKDTree
from support import getsite, irls


def assign(s, L, stats, k):
    Q = getsite(s)
    H, W = Q["src"].shape
    P = shell(s, k)
    ct = hitcells(P, Q["src"].shape)
    ct = ct[sh.contains_xy(P, *xy(ct, W).T)]
    valid = ~(Q["wet"] | Q["bld"]) & Q["e"] & (L["src"] != 3) & (L["src"] != 0)
    ct = ct[valid.ravel()[ct]]
    if len(ct) < 8:
        return
    if np.sum(Q["direct"].ravel()[ct]) < len(ct) * 0.3:
        return
    h = Q["elev"].ravel()[ct]
    center = np.array(data(s)[5][k]["center"])
    m0 = np.isin(stats[:, 1], ct)
    A = stats[m0]
    md = np.median(h)
    good = (A[:, 2] >= 3) & (A[:, 4] < 0.16) & (A[:, 5] > 0.45) & (abs(A[:, 3] - md) < 0.44)
    evidence = A[good]
    js = np.unique(evidence[:, 0])
    idx = evidence[:, 1].astype(int)
    if len(js) < 3 or len(np.unique(idx)) < max(12, 0.5 * len(ct)):
        return
    # Independently check two disjoint sets of depth frames on the original ground.
    X = xy(idx, W)
    Z = evidence[:, 3]
    np.median(Z)
    j = evidence[:, 0].astype(int)
    x = np.c_[X - center, np.ones(len(X))]
    a0, r = irls(x, Z, np.ones(len(X)), 0.06)
    if np.linalg.norm(a0[:2]) > 0.145 or np.median(r) > 0.105:
        return
    # Nearby primary point samples are a correlated consistency test, never an independent survey.
    obs = ct[Q["obs"].ravel()[ct]]
    A0 = np.c_[xy(obs, W) - center, np.ones(len(obs))]
    raw = Q["elev"].ravel()[obs]
    res = abs(A0 @ a0 - raw)
    b, e = irls(
        np.vstack([x, A0]), np.r_[Z, raw], np.r_[np.ones(len(Z)), 0.65 * np.ones(len(raw))], 0.07
    )
    if np.linalg.norm(b[:2]) > 0.12 or np.median(e) > 0.112 or np.median(res) > 0.14:
        return
    deviations = []
    for frame in js:
        sel = j != frame
        if sel.sum() < 12:
            continue
        take, err = irls(x[sel], Z[sel], np.ones(sel.sum()), 0.07)
        deviations.append(float(np.median(abs(x @ take - x @ b))))
    if len(deviations) < 3 or np.median(deviations) > 0.085:
        return
    # No wheel or vehicle elevation participates. Keep reliable primary sample heights.
    c = hitcells(P, L["src"].shape)
    c = c[valid.ravel()[c]]
    pts = xy(c, W)
    d = cKDTree(X).query(pts)[0]
    pred = (pts - center) @ b[:2] + b[2]
    change = (d < 0.77) & (L["src"].ravel()[c] == 4)
    change &= ~(pred > Q["cap"].ravel()[c] + 0.12)
    # Stencil includes the original 4 corners of every other affected cell, so demotion is explicit.
    g = L["h"].ravel()[c]
    change &= abs(g - pred) > 0.055
    if not change.any():
        return
    ids = c[change]
    row = dict(
        centroid=center,
        beta=b,
        frames=js,
        depth_cells=np.unique(idx),
        residual=quant(e),
        stability=deviations,
        corrected=ids,
        prior=g[change],
        z=pred[change],
        basis="multi-view clear hard depth; display only",
    )
    L["h"].flat[ids] = pred[change]
    for name, v in [
        ("method", 6),
        ("changed", True),
        ("untouched", False),
        ("pending", True),
        ("support", False),
    ]:
        L[name].flat[ids] = v
    return row


def recover(s):
    a = dict(np.load("candidate_land.npz"))
    stats = np.load("views.npz")["stats"] if cars(s) else None
    r = {k: t for k in cars(s) if (t := assign(s, a, stats, k))}
    dump("vacancy.json", r)
    np.savez_compressed("terrain_input.npz", **a)
    print("partly vacant vehicle footprints", list(r), flush=True)


if __name__ == "__main__":
    recover(site)
