#!/usr/bin/env python3
"""T09: independent terrain (DTM) with breakpoint preservation + backtest."""
import json, sys
from pathlib import Path
import numpy as np

PIPE = Path.home() / "data3/3D-Reconstruction/pipeline"
GRID = 0.5
STEP_M = 1.0
TREND_REACH_CELLS = 60
OBS_MIN = 3


def read_fused(p: Path):
    with open(p, "rb") as f:
        lines = []
        while True:
            ln = f.readline().decode().strip()
            lines.append(ln)
            if ln == "end_header":
                break
        nv = int([l for l in lines if l.startswith("element vertex")][0].split()[-1])
        dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                       ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
                       ("r", "u1"), ("g", "u1"), ("b", "u1")])
        a = np.frombuffer(f.read(nv * dt.itemsize), dtype=dt)
    return np.stack([a["x"], a["y"], a["z"]], 1)


def cell_median(ax, ay, az, W, H, gx0, gy0):
    gix = np.clip((ax / GRID).astype(int) - gx0, 0, W - 1)
    giy = np.clip((ay / GRID).astype(int) - gy0, 0, H - 1)
    cid = giy * W + gix
    order = np.argsort(cid, kind="stable")
    cid_s = cid[order]
    az_s = az[order]
    uniq, start = np.unique(cid_s, return_index=True)
    ends = np.append(start[1:], len(cid_s))
    zmed = np.full((H, W), np.nan)
    for u, a, b in zip(uniq.tolist(), start.tolist(), ends.tolist()):
        zmed[u // W, u % W] = np.median(az_s[a:b])
    gcnt = np.zeros((H, W), np.int32)
    np.add.at(gcnt, (giy, gix), 1)
    return zmed, gcnt


def main(site):
    root = PIPE / f"runs/{site}/t06_r1"
    fused_p = root / "from5090/fused.ply"
    if not fused_p.exists():
        fused_p = root / "fused.ply"
    xyz = read_fused(fused_p)
    frz = json.loads((PIPE / f"runs/{site}/freeze/freeze_v1.json").read_text())
    rect = frz.get("rect_xy_m") or frz.get("rect_xy_m_audit_frame")
    x0, x1, y0, y1 = rect
    inb = np.logical_and.reduce([xyz[:, 0] >= x0 - 5, xyz[:, 0] <= x1 + 5,
                                 xyz[:, 1] >= y0 - 5, xyz[:, 1] <= y1 + 5])
    P = xyz[inb]
    lab_p = PIPE / f"runs/{site}/t07_r4/vote/labels.npz"
    if lab_p.exists():
        L = np.load(lab_p)
        cls = L["point_class"]
        bad = np.isin(cls, [1, 3, 7])  # building, woody, vehicle
        keep_all = np.logical_not(bad)
        anchors_all = xyz[keep_all]
        sel = np.logical_and.reduce([anchors_all[:, 0] >= x0 - 5, anchors_all[:, 0] <= x1 + 5,
                                     anchors_all[:, 1] >= y0 - 5, anchors_all[:, 1] <= y1 + 5])
        anchors = anchors_all[sel]
        n_sem = int(bad[inb].sum())
    else:
        anchors = P
        n_sem = 0
    print(f"[{site}] anchors={len(anchors)} (excluded sem {n_sem})")
    gx0, gx1 = int(x0 / GRID), int(x1 / GRID) + 1
    gy0, gy1 = int(y0 / GRID), int(y1 / GRID) + 1
    W, H = gx1 - gx0, gy1 - gy0
    # water raster blocks terrain fill (water surface is T08's domain)
    watermask = np.zeros((H, W), bool)
    try:
        wr = np.load(PIPE / f"runs/{site}/t08_fused_raster.npz")
        WR = wr["raster"]
        wgx0, wgy0 = int(wr["gx0"]), int(wr["gy0"])
        oy, ox = max(0, gy0 - wgy0), max(0, gx0 - wgx0)
        hh = min(H, wgy0 + WR.shape[0] - gy0)
        ww = min(W, wgx0 + WR.shape[1] - gx0)
        sub = WR[oy + max(0, wgy0 - gy0):oy + max(0, wgy0 - gy0) + (hh - 0),
                 ox + max(0, wgx0 - gx0):ox + max(0, wgx0 - gx0) + (ww - 0)]
        wm = np.logical_or(sub == 1, sub == 2)
        watermask[max(0, wgy0 - gy0):max(0, wgy0 - gy0) + wm.shape[0],
                  max(0, wgx0 - gx0):max(0, wgx0 - gx0) + wm.shape[1]] = wm[:H - max(0, wgy0 - gy0), :W - max(0, wgx0 - gx0)]
    except FileNotFoundError:
        pass
    # drop anchors inside water cells
    if watermask.any():
        am = watermask[np.clip((anchors[:, 1] / GRID).astype(int) - gy0, 0, H - 1),
                       np.clip((anchors[:, 0] / GRID).astype(int) - gx0, 0, W - 1)]
        anchors = anchors[np.logical_not(am)]
        print(f"  anchors after water exclusion: {len(anchors)}")
    # geometric guard: drop anchors >2.5 m above their 5 m ring median
    # (catches unlabeled roof/crown leftovers; iterative, deterministic)
    for _ in range(2):
        zg = np.full((H, W), np.nan)
        zt, ct = cell_median(anchors[:, 0], anchors[:, 1], anchors[:, 2], W, H, gx0, gy0)
        zg[np.logical_and(np.isfinite(zt), ct > 0)] = zt[np.isfinite(zt)]
        from scipy.ndimage import generic_filter
        def ringmed(a):
            v = a[np.isfinite(a)]
            return np.median(v) if len(v) else np.nan
        ring = generic_filter(zg, ringmed, size=21, mode="nearest")
        aix = np.clip((anchors[:, 1] / GRID).astype(int) - gy0, 0, H - 1)
        aiy = np.clip((anchors[:, 0] / GRID).astype(int) - gx0, 0, W - 1)
        rz = ring[aix, aiy]
        az = anchors[:, 2]
        keepg = np.logical_or(np.isnan(rz), az - rz <= 2.5)
        if keepg.mean() < 0.999:
            print(f"  geom guard iter: dropped {int((~keepg).sum())} high anchors")
        anchors = anchors[keepg]
    zmed, gcnt = cell_median(anchors[:, 0], anchors[:, 1], anchors[:, 2], W, H, gx0, gy0)
    obs = gcnt >= OBS_MIN
    print(f"  observed cells {int(obs.sum())} of {W*H}")
    zm = np.where(obs, zmed, np.nan)
    dzx = np.abs(np.diff(zm, axis=1))
    dzy = np.abs(np.diff(zm, axis=0))
    stepx = np.logical_and(np.isfinite(dzx), dzx > STEP_M)
    stepy = np.logical_and(np.isfinite(dzy), dzy > STEP_M)
    print(f"  step edges x={int(stepx.sum())} y={int(stepy.sum())}")
    # blocked adjacency: neighbour links across step edges are removed
    linkx = np.ones((H, W - 1), bool)
    linky = np.ones((H - 1, W), bool)
    linkx[np.nonzero(stepx)] = False
    linky[np.nonzero(stepy)] = False
    # BFS trend fill from observed cells through links
    src = np.where(obs, 1, 0).astype(np.uint8)
    filled = zm.copy()
    from collections import deque
    dq = deque()
    for gy, gx in zip(*np.nonzero(obs)):
        dq.append((int(gy), int(gx)))
    reach = 0
    while dq and reach < TREND_REACH_CELLS:
        nq = len(dq)
        for _ in range(nq):
            gy, gx = dq.popleft()
            z = filled[gy, gx]
            nbrs = []
            if gx > 0 and linkx[gy, gx - 1]:
                nbrs.append((gy, gx - 1))
            if gx < W - 1 and linkx[gy, gx]:
                nbrs.append((gy, gx + 1))
            if gy > 0 and linky[gy - 1, gx]:
                nbrs.append((gy - 1, gx))
            if gy < H - 1 and linky[gy, gx]:
                nbrs.append((gy + 1, gx))
            for ny_, nx_ in nbrs:
                if src[ny_, nx_] == 0 and not watermask[ny_, nx_]:
                    src[ny_, nx_] = 2
                    filled[ny_, nx_] = z + 0.0  # flat continuation
                    dq.append((ny_, nx_))
        reach += 1
    counts = {"observed": int((src == 1).sum()), "inferred": int((src == 2).sum()),
              "unknown": int((src == 0).sum())}
    print(f"  dtm sources: {counts}")
    np.savez_compressed(PIPE / f"runs/{site}/t09_dtm.npz", z=filled, src=src,
                        gx0=gx0, gy0=gy0, grid=GRID, zmed=zmed, gcnt=gcnt,
                        linkx=linkx, linky=linky)
    (PIPE / f"runs/{site}/t09_report.json").write_text(json.dumps(
        {"site": site, "anchors": int(len(anchors)), "excluded_semantic": int(n_sem),
         "grid_m": GRID, "step_threshold_m": STEP_M, "sources": counts,
         "step_edges": {"x": int(stepx.sum()), "y": int(stepy.sum())}},
        ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
