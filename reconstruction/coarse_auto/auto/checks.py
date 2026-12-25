"""Unchanged triangle checks shared with the development reference."""

import numpy as np


def need(ok, msg):
    if not ok:
        raise ValueError(str(msg))


def pairs(a, b, selftest=False):
    lo = b.min(1)
    hi = b.max(1)
    x = a.min(1)
    y = a.max(1)
    idx = []
    jdx = []
    for i in range(0, len(x), 200):
        v = x[i : i + 200, None]
        w = y[i : i + 200, None]
        ok = (w[:, :, 0] >= lo[:, 0]) & (v[:, :, 0] <= hi[:, 0])
        for c in (1, 2):
            ok &= (w[:, :, c] >= lo[:, c]) & (v[:, :, c] <= hi[:, c])
        ii, jj = ok.nonzero()
        idx.extend(ii + i)
        jdx.extend(jj)
    u = np.array(idx, int)
    v = np.array(jdx, int)
    return (u[u < v], v[u < v]) if selftest else (u, v)


def intersect(a, b, selftest=False, eps=1e-9):
    # Intersect each triangle with the OTHER supporting plane, then overlap its 1D intervals. Excludes tangency, collinear ties and coplanar sheets.
    def normal(t):
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)

    def cut(t, d):
        y = np.roll(t, -1, axis=1)
        e = np.roll(d, -1, axis=1)
        use = (d < 0) != (e < 0)
        i, j = use.nonzero()
        need(len(i) == len(t) * 2, "strict cuts")
        return (t[i, j] + (y[i, j] - t[i, j]) * (d[i, j] / (d[i, j] - e[i, j]))[:, None]).reshape(
            -1, 2, 3
        )

    i, j = pairs(a, b, selftest)
    A0 = a[i]
    B0 = b[j]
    n = normal(A0)
    m = normal(B0)
    p = np.einsum("ijk,ik->ij", A0 - B0[:, :1], m)
    q = np.einsum("ijk,ik->ij", B0 - A0[:, :1], n)
    ok = (p.min(1) < -eps) & (p.max(1) > eps) & (q.min(1) < -eps) & (q.max(1) > eps)
    f = cut(A0[ok], p[ok])
    g = cut(B0[ok], q[ok])
    u = f[:, 1] - f[:, 0]
    w = np.linalg.norm(u, axis=1)
    u /= np.maximum(w[:, None], 1e-30)
    r = np.einsum("ijk,ik->ij", g - f[:, :1], u)
    lo = np.maximum(0, r.min(1))
    hi = np.minimum(w, r.max(1))
    good = (hi - lo) > 1e-7
    return (
        i[ok][good],
        j[ok][good],
        (f[:, 0] + lo[:, None] * u)[good],
        (f[:, 0] + hi[:, None] * u)[good],
    )


def bary(t, p):
    a = t[..., 1, :2] - t[..., 0, :2]
    b = t[..., 2, :2] - t[..., 0, :2]
    d = p[..., :2] - t[..., 0, :2]
    det = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    valid = np.abs(det) > 1e-15
    dd = np.where(valid, det, 1.0)
    x = (d[..., 0] * b[..., 1] - d[..., 1] * b[..., 0]) / dd
    y = (d[..., 1] * a[..., 0] - d[..., 0] * a[..., 1]) / dd
    return np.stack([1 - x - y, x, y], -1), valid


def extreme(t, g):
    # Clip projected closed segments in barycentric space. Test both directions; vertical tyre facets are included by tyre edges.
    best = None
    for s, (edges, faces) in enumerate(((t, g), (g, t))):
        a = edges.reshape(-1, 3)
        b = np.roll(edges, -1, axis=1).reshape(-1, 3)
        L0, ok = bary(faces[None, :, :, :], a[:, None])
        L1, _ = bary(faces[None, :, :, :], b[:, None])
        v = L1 - L0
        root = -L0 / np.where(np.abs(v) > 1.0e-14, v, 1.0)
        low = np.maximum(0, np.where(v > 1.0e-14, root, -np.inf).max(-1))
        high = np.minimum(1, np.where(v < -1.0e-14, root, np.inf).min(-1))
        i, j = np.where(
            ok & (low <= high + 1.0e-11) & ~((abs(v) <= 1.0e-14) & (L0 < -1.0e-11)).any(-1)
        )
        if len(i) == 0:
            continue
        for k in [low[i, j], high[i, j]]:
            p = a[i] + k[:, None] * (b[i] - a[i])
            z = np.sum((L0[i, j] + k[:, None] * v[i, j]) * faces[j, :, 2], axis=1)
            dh = (z - p[:, 2]) if s else (p[:, 2] - z)
            u = dh.argmin()
            if best is None or dh[u] < best[0]:
                best = (
                    float(dh[u]),
                    int(i[u] // 3 if s else j[u]),
                    int(j[u] if s else i[u] // 3),
                    [*p[u, :2], z[u] if s else p[u, 2]],
                    s,
                )
    return best
