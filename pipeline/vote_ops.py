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


def smooth_edge_aware(lab_best, w_best, evi, conf, adj_pairs, fn,
                      class_cnt=None, rounds=2, min_angle_deg=30.0):
    """Exact edge-aware smoothing. Returns updated arrays and flip counts."""
    lab = lab_best.copy(); ev = evi.copy(); cf = conf.copy()
    cnt = class_cnt.copy() if class_cnt is not None else None
    smoothed = np.zeros(len(lab), np.uint8)
    flips = []
    cos_thr = np.cos(np.radians(min_angle_deg))
    for _ in range(rounds):
        if len(adj_pairs) == 0:
            flips.append(0); continue
        a, b = adj_pairs[:, 0], adj_pairs[:, 1]
        same = np.einsum("ij,ij->i", fn[a], fn[b]) > cos_thr
        a, b = a[same], b[same]
        if len(a) == 0:
            flips.append(0); continue
        wa, wb = w_best[a], w_best[b]
        weaker = np.where(wa < wb, a, b)
        stronger = np.where(wa < wb, b, a)
        flippable = ((lab[weaker] != lab[stronger]) & (ev[weaker] != 1)
                     & (ev[stronger] > 0) & (lab[stronger] > 0))
        idx = weaker[flippable]; src = stronger[flippable]
        if len(idx):
            lab[idx] = lab[src]
            ev[idx] = 2
            cf[idx] = cf[src] * 0.5
            smoothed[idx] = 1
            if cnt is not None:
                cnt[idx] = 0
        flips.append(int(len(idx)))
    return lab, ev, cf, smoothed, cnt, flips
