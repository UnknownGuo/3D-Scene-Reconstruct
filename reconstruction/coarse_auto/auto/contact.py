"""Full-tyre contact, support area and triangle crossings in a common coordinate system."""

import ctypes
from collections import Counter
from functools import lru_cache

import checks as audit
import numpy as np
import shapely as sh
from scene import asset, clean, data, home, quant, world

cp = ctypes.CDLL(str(home / "tmp/clip.so")).closest
ptr = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
cp.argtypes = [ptr, ctypes.c_int, ptr, ctypes.c_int, ptr]
cp.restype = None


def min_gap(T, B):
    A = np.ascontiguousarray(T, dtype=np.float64)
    B = np.ascontiguousarray(B, dtype=np.float64)
    assert A.shape[1:] == B.shape[1:] == (3, 3)
    ans = np.zeros((len(B), 5))
    cp(A, len(A), B, len(B), ans)
    return ans


@lru_cache(1)
def closed():
    return dict(np.load("shells.npz"))


@lru_cache(None)
def groups(s, k):
    q = data(s)[5][k]
    t = q["template"]
    d = closed()
    v = d[t + "_v"].astype(float)
    f = d[t + "_f"]
    part = d[t + "_part"]
    parts = [f[part == i] for i in (1, 2, 3, 4, 0)]
    contacts = asset(t)["contacts"]
    ends = []
    for i, g in enumerate(parts[:4]):
        V = np.unique(v[np.unique(g)], axis=0)
        bottom = V[V[:, 2] < V[:, 2].min() + 1e-5]
        assert len(bottom) == 2
        assert np.linalg.norm(bottom.mean(0) - contacts[i]) < 1.0e-4
        ends.extend(bottom)
    return v, parts, contacts, np.array(ends)


def region(S, mesh):
    X = mesh.reshape(-1, 3)
    return S.subset((*X[:, :2].min(0), *X[:, :2].max(0)))


def point(S, p):
    z, idx = S.at(p)
    if not len(idx):
        return dict(xyz=p, source=0, ok=False, off=False, d=None)
    i = idx[np.argmax(z)]
    return dict(
        xyz=p,
        d=float(p[2] - z.max()),
        low=float(p[2] - z.min()),
        source=int(S.src[i]),
        off=bool(np.all(S.src[idx] != 4)),
        ok=bool(S.ok[idx].all() and np.ptp(z) < 0.01),
        face=int(i),
        cell=int(S.c[i]),
        incident=idx,
    )


def fast(S, s, k, M, vext=None):
    v, parts, nom, end = groups(s, k)
    X = world(v, M) if vext is None else vext
    nominal = world(nom, M)
    w = []
    ids0 = []
    for i, f in enumerate(parts):
        tri = X[f]
        g = region(S, tri)
        z = min_gap(tri, S.t[g])[:, 0]
        u = z < 1.0e6
        w.append(z[u].min() if u.any() else np.nan)
        ids0.append(S.ok[g[u]].all() and u.any())
    return np.array(w), np.array(ids0), nominal


def inspect(S, s, k, M, strict=True, V=None):
    v, parts, n0, e0 = groups(s, k)
    X = world(v, M) if V is None else V
    p0 = world(n0, M)
    es = world(e0, M)
    X[parts[-1]]
    w = []
    for i, f in enumerate(parts):
        t = X[f]
        g = region(S, t)
        B = S.t[g]
        out = min_gap(t, B)
        live = out[:, 0] < 1.0e6

        def measure(mask):
            u = np.where(live & mask)[0]
            if not len(u):
                return None
            j = u[np.argmin(out[u, 0])]
            return dict(
                minimum=out[j, 0],
                xyz=out[j, 1:4],
                face=g[j],
                t=int(out[j, 4]),
                cell=S.c[g[j]],
                source=S.src[g[j]],
            )

        val = measure(live)
        vis = measure(S.src[g] != 4)
        ok = measure(S.ok[g])
        rec = dict(all=val, off=vis, supported=ok)
        if strict:
            i0, j, p, q = audit.intersect(t, B)
            widx = []
            if len(S.wall):
                lo = t.min((0, 1))
                hi = t.max((0, 1))
                if ((S.wall.max((0, 1)) >= lo) & (S.wall.min((0, 1)) <= hi)).all():
                    widx = audit.intersect(t, S.wall)[0]
            rec.update(
                cross=int(len(j) + len(widx)),
                cross_riser=len(widx),
                cross_off=int((S.src[g[j]] != 4).sum() + len(widx)),
                x_cells=np.unique(S.c[g[j]]),
            )
        if i < 4:
            rec.update(nominal=point(S, p0[i]), ends=[point(S, p) for p in es[2 * i : 2 * i + 2]])
            if strict:
                geom = sh.polygons(t[:, :, :2])
                poly = sh.union_all(geom[sh.area(geom) > 0])
                cut = sh.area(sh.intersection(sh.polygons(B[:, :, :2]), poly)) / poly.area
                rec.update(
                    area=cut.sum(),
                    covered=cut[S.ok[g]].sum(),
                    after_hide=cut[S.src[g] != 4].sum(),
                    inferred=cut[S.src[g] == 2].sum(),
                )
            w.append(rec)
        else:
            body = rec
    return dict(M=M, wheels=w, body=body)


def collide(t0, t1):
    l = t0.min((0, 1))
    u = t0.max((0, 1))
    v = t1.min((0, 1))
    w = t1.max((0, 1))
    if np.any(l > w) or np.any(v > u):
        return 0
    i, j, p, q = audit.intersect(t0, t1)
    return int(len(i))


def summarize(b):
    r = b["objects"]
    wh = [u for v in r.values() for u in v["wheels"]]
    A = np.array([u["all"]["minimum"] if u["all"] else np.nan for u in wh])
    B = np.array([u["off"]["minimum"] if u["off"] else np.nan for u in wh])
    d = np.array([u["nominal"]["d"] if u["nominal"]["d"] != None else np.nan for u in wh])
    return clean(
        dict(
            cars=len(r),
            wheels=len(wh),
            nom=Counter(int(u["nominal"]["source"]) for u in wh),
            nodata=(~np.isfinite(d)).sum(),
            nom15=(abs(d) > 0.15).sum(),
            nomP90=quant(abs(d)),
            tire15=(A < -0.15).sum(),
            tireabs15=(abs(A) > 0.15).sum(),
            worst=A.min() if len(A) else None,
            off15=(B < -0.15).sum(),
            off_empty=(~np.isfinite(B)).sum(),
            nom_ok=sum(u["nominal"]["ok"] for u in wh),
            area_ok=sum(u["covered"] > 0.999999 for u in wh),
            ends15=sum(any(x["d"] is None or abs(x["d"]) > 0.15 for x in u["ends"]) for u in wh),
            off_area=sum(u["after_hide"] > 0.999999 for u in wh),
            entire4=sum(all(u["covered"] > 0.999999 for u in e["wheels"]) for e in r.values()),
            real_cross=sum(u["cross"] > 0 for u in wh),
            real_off=sum(u["cross_off"] > 0 for u in wh),
            body_cross=sum(v["body"]["cross"] > 0 for v in r.values()),
            body_cross_off=sum(v["body"]["cross_off"] > 0 for v in r.values()),
            pairs=b["pairs"],
            walls=b["walls"],
        )
    )


def slope0(M):
    return -M[:2, 2] / M[2, 2]


def set_slope(M, beta):
    u = M[:2, 0] / np.linalg.norm(M[:2, 0])
    a = np.r_[u, u @ beta]
    a /= np.linalg.norm(a)
    z = np.r_[-beta, 1.0]
    z /= np.linalg.norm(z)
    m = M.copy()
    m[:3, :3] = np.column_stack([a, np.cross(z, a), z]) * np.linalg.norm(M[:3, :3], axis=0)
    return m


def tri_car(s, k, M):
    v, parts, _, _ = groups(s, k)
    return world(v, M)[np.concatenate(parts)]
