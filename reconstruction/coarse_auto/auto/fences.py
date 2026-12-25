import numpy as np
from scipy.spatial import cKDTree


def fences(z, wet, bld, dz):
    # Conservative break candidates only. Mark edges where directly adjacent hard samples disagree.
    # No label inside the blinded hole. Banned cells use both entry/exit edges.
    ban = wet | bld
    E = np.zeros((2, *z.shape), bool)
    E[0, 1:] = (abs(np.diff(z, axis=0)) >= dz) | ban[1:] | ban[:-1]
    E[1, :, 1:] = (abs(np.diff(z, axis=1)) >= dz) | ban[:, 1:] | ban[:, :-1]
    return E


def occludes(E, targets, nearby, valid):
    # segment from cell centre to cell centre, intersect each horizontal or vertical grid edge.
    # exact corner touches test both incident edges.
    mask = np.zeros_like(valid)
    if not E.any():
        return mask
    row, col = np.nonzero(valid)
    i, j = targets[row].T
    m, n = nearby[row, col].T
    blocked = np.zeros(len(i), bool)
    for e, t, x, a, b in [(E[0], i, j, m, n), (E[1].T, j, i, n, m)]:
        length = abs(a - t)
        step = np.sign(a - t)
        for r in range(length.max(initial=0)):
            u = np.flatnonzero((length > r) & ~blocked)
            c = t[u] + r * step[u] + (step[u] > 0)
            q = x[u] + 0.5 + (r + 0.5) * (b[u] - x[u]) / length[u]
            blocked[u] |= (
                e[c, np.floor(q + 1e-8).astype(int)] | e[c, np.floor(q - 1e-8).astype(int)]
            )
    mask[row, col] = blocked
    return mask


# Unchanged local estimator from v5p/road.py except occluded support veto and nearest recheck.
def plane(raw, water, targets, k, E=None, power=1.0):
    """All arguments are in grid coordinates except heights. No precomputed heights accepted."""
    train = np.argwhere(np.isfinite(raw) & ~water)
    n = len(targets)
    dst = np.full((n, 8), np.nan)
    if len(train) < 12 or not n:
        return dst
    rad = k / 2 + 6.0
    vad = max(64, min(400, int(np.pi * rad**2)))
    d, idx = cKDTree(train).query(targets, k=vad, distance_upper_bound=rad)
    near = (d[:, 0] <= k / 2 + 0.5) & (d[:, 11] < rad)
    # Water or ambiguous land in or directly beside the support stencil disqualifies the target.
    if water.any():
        wd = cKDTree(np.argwhere(water)).query(targets)[0]
        near &= wd > np.maximum(3, d[:, 0] + 1.0)
    goodidx = np.flatnonzero(near)
    for j in range(0, len(goodidx), 600):
        ii = goodidx[j : j + 600]
        ids = idx[ii].clip(max=len(train) - 1)
        t = train[ids]
        z = raw[tuple(t.transpose(2, 0, 1))]
        d0 = d[ii] * 0.5
        finite = np.isfinite(d0)
        if E is not None:
            finite &= ~occludes(E, targets[ii], t, finite)
            ok = (finite.sum(1) >= 12) & (
                np.min(np.where(finite, d0, np.inf), axis=1) <= (k / 2 + 0.5) * 0.5
            )
            if water.any():
                ok &= wd[ii] > np.maximum(3, np.min(np.where(finite, d0, np.inf), axis=1) * 2 + 1.0)
            if not ok.any():
                continue
            t, z, d0, finite, ii = t[ok], z[ok], d0[ok], finite[ok], ii[ok]
        x = (t - targets[ii, None]) * 0.5
        X = np.concatenate((x, np.ones((*t.shape[:2], 1))), axis=2)
        wt = (0.36 + np.square(d0)) ** (-power)
        wt[~finite] = 0
        w = wt.copy()
        I = np.eye(3) * 1e-8
        for _ in range(4):
            A = X.transpose(0, 2, 1) * w[:, None, :]
            beta = np.linalg.solve(A @ X + I, A @ z[:, :, None])[:, :, 0]
            err = np.abs(z - (X @ beta[:, :, None])[:, :, 0])
            w = wt * np.minimum(1, 0.09 / np.maximum(err, 0.001))
        agree = (err < 0.22) & finite
        ratio = agree.sum(1) / finite.sum(1)
        keep_rough = np.sqrt((wt * err**2 * agree).sum(1) / np.maximum(1e-7, (wt * agree).sum(1)))
        angles = np.where(agree, np.arctan2(x[:, :, 0], x[:, :, 1]), np.inf)
        angles.sort(axis=1)
        nagree = agree.sum(1)
        angles[~np.isfinite(angles)] = np.repeat(
            angles[:, 0] + 2 * np.pi, (~np.isfinite(angles)).sum(1)
        )
        angles[nagree == 0] = 0
        gap = np.max(np.diff(np.c_[angles, angles[:, 0] + 2 * np.pi], axis=1), axis=1)
        local = np.where(finite, np.minimum(err, 0.6), 0.0)
        # The raw ring cannot be split into opposing high and low levels.
        rms = np.sqrt((wt * local**2).sum(1) / wt.sum(1))
        out = (
            (nagree >= 12)
            & (ratio >= 0.8)
            & (gap <= np.deg2rad(168))
            & (np.linalg.norm(beta[:, :2], axis=1) <= 0.21)
            & (keep_rough <= 0.13)
            & (rms <= 0.18)
        )
        dst[ii] = np.c_[
            np.where(out, beta[:, 2], np.nan),
            rms,
            ratio,
            gap,
            np.where(finite, d0, np.inf).min(1),
            nagree,
            beta[:, :2],
        ]
    return dst
