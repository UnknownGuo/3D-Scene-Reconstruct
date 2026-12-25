"""Automatic repair of frozen vehicle templates. Cannot mutate a source asset."""

import numpy as np
import trimesh as tm
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

EPS = 1.0e-5


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def prim(x, g):
    return tm.Trimesh(x, g, process=False)


def weld(v):
    p = cKDTree(v).query_pairs(EPS, output_type="ndarray")
    idx = np.arange(len(v))
    np.minimum.at(idx, p[:, 1], p[:, 0])
    require(np.array_equal(idx, idx[idx]), "ambiguous weld chain")
    x, ref, inv = np.unique(v[idx].astype("f"), axis=0, return_index=True, return_inverse=True)
    return x.astype(float), idx[ref], inv.ravel()


def joints(x, g, line):
    ids = np.arange(len(x))
    n0 = len(g)
    for iteration in range(15):
        m = prim(x, g)
        edges = m.edges_unique[np.bincount(m.edges_unique_inverse) != 2]
        spl = {}
        for a, b in edges:
            d = x[b] - x[a]
            r = (x - x[a]) @ d / (d @ d)
            k = np.flatnonzero(
                (np.linalg.norm(x[a] + r[:, None] * d - x, axis=1) < EPS)
                & (r > 0)
                & (r < 1)
                & (ids != a)
                & (ids != b)
            )
            if len(k):
                spl[a, b] = spl[b, a] = k[0]
        if not spl:
            return g, line, len(g) - n0
        new = []
        orig = []
        for (i, j, k), h in zip(g, line):
            for a, b, c in ((i, j, k), (j, k, i), (k, i, j)):
                if (a, b) in spl:
                    mid = spl[a, b]
                    new.extend([(a, mid, c), (mid, b, c)])
                    orig.extend((h, h))
                    break
            else:
                new.append((i, j, k))
                orig.append(h)
        g = np.array(new)
        line = np.array(orig)
    raise ValueError("split limit")


def clean(x, g, line):
    _, inv, cnt = np.unique(np.sort(g, axis=1), axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    require(cnt.max() <= 2, "ambiguous duplicates")
    for q in np.flatnonzero(cnt == 2):
        t, u = g[inv == q]
        require(
            any(np.array_equal(np.roll(t[::-1], i), u) for i in range(3)), "co-oriented duplicate"
        )
    removed = line[cnt[inv] > 1].tolist()
    g = g[cnt[inv] == 1]
    line = line[cnt[inv] == 1]
    m = prim(x, g)
    b = np.bincount(m.edges_unique_inverse)
    boundary = m.edges_unique[(b == 1) | (b == 3)]
    caps = []
    fill = 0
    if len(boundary):
        ids, freq = np.unique(boundary, return_counts=True)
        require(len(ids) == 4 and np.all(freq == 2), "unrecognized boundary")
        require(
            np.linalg.svd(x[ids] - x[ids].mean(0), compute_uv=False)[-1] < EPS,
            "non-planar boundary",
        )
        if np.count_nonzero(b == 3) == 3:
            take = np.isin(g, ids).all(1)
            require(take.sum() == 2, "ambiguous internal cap")
            caps = line[take].tolist()
            g = g[~take]
            line = line[~take]
        else:
            require(np.count_nonzero(b == 1) == 4 and np.max(b) == 2, "unsupported opening")
            require(tm.repair.fill_holes(m), "open hole")
            fill = len(m.faces) - len(g)
            require(
                fill == 2 and np.array_equal(m.faces[:-2], g) and np.isin(m.faces[-2:], ids).all(),
                "unbounded patch",
            )
            g = m.faces.copy()
            line = np.r_[line, [-1, -1]]
    return g, line, dict(opposite=removed, cap=caps, fill=fill)


def solid(x, g):
    m = prim(x, g)
    require(m.is_volume and min(m.area_faces) > 1e-9, "not a closed oriented solid")
    require(
        len(np.unique(g)) == len(x) and len(np.unique(x, axis=0)) == len(x),
        "loose or duplicate vertex",
    )
    # A closed vertex link is a single cycle, not several fans touching at a point.
    links = [{} for _ in x]
    for i, j, k in g:
        for a, b, c in ((i, j, k), (j, k, i), (k, i, j)):
            links[a][b] = c
    for link in links:
        v = first = next(iter(link))
        while v in link:
            v = link.pop(v)
        require(v == first and not link, "pinched vertex")
    return float(m.volume)


def unpinch(x, g, local):
    # Separate distinct link cycles only. A single fan must never be split.
    links = [{} for _ in x]
    extra = 0
    for i, j, k in g:
        for a, b, c in ((i, j, k), (j, k, i), (k, i, j)):
            require(b not in links[a], "repeated directed edge")
            links[a][b] = c
    for k, link in enumerate(links):
        cycles = []
        while link:
            v = first = next(iter(link))
            loop = []
            while v in link:
                loop.append(v)
                v = link.pop(v)
            require(v == first, "open vertex fan")
            cycles.append(loop)
        if len(cycles) <= 1:
            continue
        require(len(cycles) == 2, "ambiguous pinch")
        loop = min(cycles, key=lambda group: np.linalg.norm(x[group] - x[k], axis=1).max())
        shift = x[loop].mean(0) - x[k]
        require(np.linalg.norm(shift) > EPS, "zero inset")
        hits = np.any(g == k, axis=1) & (np.isin(g, loop).sum(axis=1) == 2)
        require(hits.sum() == len(loop), "interlocked fans")
        g[hits[:, None] & (g == k)] = len(x)
        x = np.vstack((x, x[k] + shift * (0.00005 / np.linalg.norm(shift))))
        local = np.r_[local, local[k]]
        extra += 1
    return x, g, local, extra


def piece(v, g, line, src):
    x, ref, inv = weld(v)
    g = inv[g]
    g, line, ns = joints(x, g, line)
    g, line, event = clean(x, g, line)
    m = prim(x, g)
    adj = m.face_adjacency
    count, label = connected_components(
        coo_matrix((np.ones(len(adj)), adj.T), shape=(len(g),) * 2), directed=False
    )
    result = []
    seen = set()
    moves = 0
    for k in sorted(range(count), key=lambda k: -np.sum(label == k)):
        ix, loc = np.unique(g[label == k], return_inverse=True)
        loc = loc.reshape(-1, 3)
        xyz = x[ix].copy()
        shared = np.array([i for i, b in enumerate(ix) if b in seen], dtype=int)
        xyz, loc, local, n = unpinch(xyz, loc, src[ref[ix]])
        moves += n
        solid(xyz, loc)
        if len(shared):
            require(len(shared) == 2 and len(loc) < len(g) // 2, "unexpected shell intersection")
            direction = xyz.mean(0) - xyz[shared]
            xyz[shared] += 5.0e-5 * direction / np.linalg.norm(direction, axis=1, keepdims=True)
            moves += len(shared)
        seen.update(ix)
        solid(xyz.astype("f"), loc)
        result.append((xyz, loc, local, line[label == k]))
    event.update(splits=ns, parts=int(count), insets=moves)
    return result, event


def compact(a, f):
    groups = a["names"]
    require((groups[f] == groups[f[:, 0:1]]).all(), "mixed part")
    V = []
    F = []
    I = []
    L = []
    events = {}
    cursor = 0
    for name in np.unique(groups):
        src = np.flatnonzero(groups == name)
        line = np.flatnonzero(groups[f[:, 0]] == name)
        g = np.searchsorted(src, f[line])
        pieces, events[str(name)] = piece(a["v"][src], g, line, src)
        for x, g, oi, of in pieces:
            V.append(x)
            F.append(g + cursor)
            I.append(oi)
            L.append(of)
            cursor += len(x)
    x = np.vstack(V).astype("f")
    g = np.vstack(F).astype("i")
    oi = np.concatenate(I)
    of = np.concatenate(L)
    solid(x, g)
    require(np.linalg.norm(x - a["v"][oi], axis=1).max() <= 0.0001, "displacement")
    require(
        np.allclose(
            np.stack([x.min(0), x.max(0)]),
            np.stack([a["v"].min(0), a["v"].max(0)]),
            atol=EPS,
            rtol=0,
        ),
        "bounds drift",
    )
    return dict(
        v=x, f=g, old_vertex=oi, old_face=of, names=groups[oi], contacts=a["contacts"].copy()
    ), events


def stable_faces(vertices, triangles):
    v = np.asarray(vertices, dtype="d")
    f = triangles.copy()
    t = v[f]
    D = np.linalg.norm(t - np.roll(t, 1, axis=1), axis=2)
    area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    changed = []
    for i in np.flatnonzero(area / np.maximum(1.0e-9, D.max(1)) < 2.0e-5):
        j = int(D[i].argmax())
        a, b, c = f[i, [j - 1, j, (j + 1) % 3]]
        neighbours = np.where((np.isin(f, [a, b]).sum(1) == 2) & (np.arange(len(f)) != i))[0]
        assert len(neighbours) == 1
        n = neighbours[0]
        d = next(x for x in f[n] if x != a and x != b)
        row = list(f[n])
        if row[(row.index(a) + 1) % 3] != b:
            a, b = b, a
        f[i] = [a, c, d]
        f[n] = [c, b, d]
        new = v[f[[i, n]]]
        A = np.linalg.norm(np.cross(new[:, 1] - new[:, 0], new[:, 2] - new[:, 0]), axis=1)
        assert A.min() > 1.0e-6 and abs(np.sum(A) - area[i] - area[n]) < 2.0e-5
        changed.append([int(i), int(n)])
    return f, changed
