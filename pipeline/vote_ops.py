#!/usr/bin/env python3
"""Pure deterministic vote operations for unit tests and the 3D pipeline."""
import numpy as np


def face_adjacency_lean(F):
    if len(F) == 0:
        return np.zeros((0, 2), np.int32)
    nf = len(F)
    tri = np.tile(np.arange(nf, dtype=np.int64), 3)  # edge-major: 3 edges per face in concatenation order
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=0).astype(np.int64)
    e.sort(axis=1)
    key = e[:, 0] * (int(F.max()) + 1) + e[:, 1]
    order = np.argsort(key)
    key = key[order]; tri = tri[order]
    dup = np.where(np.diff(key) == 0)[0]
    a = tri[dup]; b = tri[dup + 1]
    ok = a != b
    return np.stack([a[ok], b[ok]], axis=1).astype(np.int32)


def aggregate_frame(fids, labs, weights, nf, ncls):
    """Aggregate one frame by face/class with per-face pixel normalization.

    Returns:
      add        (nf, ncls+1) mean weight per face/class for this frame
      face_pixels(nf,) number of valid pixels on each face
      class_faces (ncls+1,) faces with at least one valid pixel of that class
    """
    fids = np.asarray(fids, np.int64)
    labs = np.asarray(labs, np.int64)
    weights = np.asarray(weights, np.float64)
    add = np.zeros((nf, ncls + 1), np.float64)
    if len(fids) == 0:
        return add, np.zeros(nf, np.int64), np.zeros(ncls + 1, np.int64)
    face_pixels = np.bincount(fids, minlength=nf).astype(np.int64)
    denom = np.maximum(face_pixels, 1)
    for L in np.unique(labs):
        if L <= 0 or L > ncls:
            continue
        m = labs == L
        sums = np.bincount(fids[m], weights=weights[m], minlength=nf)
        add[:, L] = sums / denom
    class_faces = np.zeros(ncls + 1, np.int64)
    for L in np.unique(labs):
        if 0 < L <= ncls:
            class_faces[L] = len(np.unique(fids[labs == L]))
    return add, face_pixels, class_faces


def classify_evidence(valid_view_count, class_view_count, w_best,
                      observed_min_views=3, observed_min_class_views=2):
    """0 unknown, 1 direct observed, 2 inferred; never promotes zero weight."""
    v = np.asarray(valid_view_count)
    c = np.asarray(class_view_count)
    w = np.asarray(w_best)
    evi = np.zeros(len(w), np.uint8)
    obs = (v >= observed_min_views) & (c >= observed_min_class_views) & (w > 0)
    inf = (v >= 1) & (w > 0) & (~obs)
    evi[obs] = 1
    evi[inf] = 2
    return evi


def estimate_local_ground(points_xyz, xy, radius=15.0, percentile=5.0):
    """Estimate local ground height from nearby points, or None if unsupported.

    ``points_xyz`` is (N,3); ``xy`` is a 2-vector.  A single global percentile
    is not used: a local neighborhood is required so a slope or a tall wall
    cannot silently set the ground for the whole mesh.
    """
    p = np.asarray(points_xyz, np.float64)
    q = np.asarray(xy, np.float64).reshape(2)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) == 0:
        return None
    d2 = (p[:, 0] - q[0]) ** 2 + (p[:, 1] - q[1]) ** 2
    near = p[d2 <= radius * radius, 2]
    if len(near) < 3:
        return None
    return float(np.percentile(near, percentile))


def sample_hole_candidates(candidates, max_total=500):
    """Deterministically sample candidates with a shared per-frame budget.

    Candidates are dicts/tuples in scan order.  Identical (frame, pixel) pairs
    are deduplicated before sampling; the result never exceeds max_total.
    """
    max_total = max(0, int(max_total))
    if max_total == 0:
        return []
    seen = set()
    unique = []
    for c in candidates:
        if isinstance(c, dict):
            key = (c.get("frame"), c.get("pixel"))
        elif isinstance(c, (tuple, list)) and len(c) >= 2:
            key = (c[0], c[1])
        else:
            key = id(c)
        if key in seen:
            continue
        seen.add(key)
        unique.append(c)
    if len(unique) <= max_total:
        return unique
    step = max(1, int(np.ceil(len(unique) / max_total)))
    return unique[::step][:max_total]



def smooth_faces(lab_best, w_best, evi, conf, adj_pairs, fn,
                 class_cnt=None, rounds=2, min_angle_deg=30.0):
    """Deterministic edge-aware smoothing.

    Each round uses one snapshot.  A direct observed face is never changed.
    A target chooses the strongest adjacent source (strictly greater weight);
    equal strongest sources are resolved by the lower face id.  The result
    carries ``propagated_weight`` separately from the direct ``w_best``.
    """
    lab = lab_best.copy()
    ev = evi.copy()
    cf = conf.copy()
    cnt = class_cnt.copy() if class_cnt is not None else None
    smoothed = np.zeros(len(lab), np.uint8)
    prop_w = np.zeros(len(lab), np.float32)
    flips = []
    cos_thr = np.cos(np.radians(min_angle_deg))
    n = len(lab)
    adj = [[] for _ in range(n)]
    if len(adj_pairs):
        for a, b in np.asarray(adj_pairs, np.int64):
            adj[int(a)].append(int(b))
            adj[int(b)].append(int(a))
        for lst in adj:
            lst.sort()
    for _ in range(rounds):
        snap_lab = lab.copy()
        snap_ev = ev.copy()
        snap_cf = cf.copy()
        snap_w = np.asarray(w_best).copy()
        changed = []
        for target in range(n):
            if snap_ev[target] == 1 or snap_lab[target] == 0:
                continue
            best = None
            best_w = float(snap_w[target])
            for src in adj[target]:
                if int(src) == int(target):
                    continue
                if snap_ev[src] <= 0 or snap_lab[src] == 0:
                    continue
                if np.dot(fn[target], fn[src]) <= cos_thr:
                    continue
                if snap_lab[src] == snap_lab[target]:
                    continue
                sw = float(snap_w[src])
                if sw <= float(snap_w[target]):
                    continue
                if best is None or sw > best_w or (sw == best_w and src < best):
                    best = int(src)
                    best_w = sw
            if best is None:
                continue
            lab[target] = snap_lab[best]
            ev[target] = 2
            cf[target] = snap_cf[best] * 0.5
            prop_w[target] = snap_w[best] * 0.5
            smoothed[target] = 1
            if cnt is not None:
                cnt[target] = 0
            changed.append(target)
        flips.append(len(changed))
    return lab, ev, cf, smoothed, cnt, flips, prop_w


def smooth_edge_aware(lab_best, w_best, evi, conf, adj_pairs, fn,
                      class_cnt=None, rounds=2, min_angle_deg=30.0):
    """Backward-compatible 6-value wrapper around :func:`smooth_faces`."""
    lab, ev, cf, sm, cnt, flips, _ = smooth_faces(
        lab_best, w_best, evi, conf, adj_pairs, fn,
        class_cnt=class_cnt, rounds=rounds, min_angle_deg=min_angle_deg)
    return lab, ev, cf, sm, cnt, flips
