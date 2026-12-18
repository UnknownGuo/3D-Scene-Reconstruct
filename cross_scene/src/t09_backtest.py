#!/usr/bin/env python3
"""T09 occlusion backtest: hold out observed DTM windows, refit, compare.

Windows: square observed regions with inner spans 4.5 / 9.5 / 19.5 m
(fixed seed, non-overlapping per size). Refit = BFS trend fill from the
window boundary through step-blocked links. Report per window P90 abs
error, grouped by boundary roughness (P95-P5 of boundary z) and span.
"""
import json, sys
from pathlib import Path
import numpy as np
from collections import deque

PIPE = Path.home() / "data3/3D-Reconstruction/pipeline"
GRID = 0.5


def refit_window(Z, SRC, linkx, linky, hold):
    """Return refilled z for the held-out mask (BFS from surrounding)."""
    H, W = Z.shape
    z = np.where(hold, np.nan, Z)
    filled = z.copy()
    seen = np.where(hold, False, SRC > 0)
    dq = deque()
    for gy, gx in zip(*np.nonzero(np.logical_and(np.logical_not(hold), SRC > 0))):
        dq.append((int(gy), int(gx)))
    while dq:
        gy, gx = dq.popleft()
        nb = []
        if gx > 0 and linkx[gy, gx - 1] and not seen[gy, gx - 1]:
            nb.append((gy, gx - 1))
        if gx < W - 1 and linkx[gy, gx] and not seen[gy, gx + 1]:
            nb.append((gy, gx + 1))
        if gy > 0 and linky[gy - 1, gx] and not seen[gy - 1, gx]:
            nb.append((gy - 1, gx))
        if gy < H - 1 and linky[gy, gx] and not seen[gy + 1, gx]:
            nb.append((gy + 1, gx))
        for ny_, nx_ in nb:
            seen[ny_, nx_] = True
            filled[ny_, nx_] = filled[gy, gx]
            dq.append((ny_, nx_))
    return filled


def main(site):
    d = np.load(PIPE / f"runs/{site}/t09_dtm.npz")
    Z, SRC, linkx, linky = d["z"], d["src"], d["linkx"], d["linky"]
    H, W = Z.shape
    rng = np.random.default_rng(73)
    obs = SRC == 1
    spans = [int(4.5 / GRID), int(9.5 / GRID), int(19.5 / GRID)]
    out = []
    for span in spans:
        k = 0
        tries = 0
        n_win = 0
        while n_win < 24 and tries < 4000:
            tries += 1
            gx = rng.integers(2, W - span - 2)
            gy = rng.integers(2, H - span - 2)
            win = np.zeros((H, W), bool)
            win[gy:gy + span, gx:gx + span] = True
            if obs[win].mean() < 0.97:
                continue
            bnd = []
            for bx in range(gx - 1, gx + span + 1):
                if SRC[gy - 1, bx] == 1:
                    bnd.append(Z[gy - 1, bx])
                if SRC[gy + span, bx] == 1:
                    bnd.append(Z[gy + span, bx])
            for by in range(gy, gy + span):
                if SRC[by, gx - 1] == 1:
                    bnd.append(Z[by, gx - 1])
                if SRC[by, gx + span] == 1:
                    bnd.append(Z[by, gx + span])
            if len(bnd) < 8:
                continue
            bnd = np.array(bnd)
            rough = float(np.percentile(bnd, 95) - np.percentile(bnd, 5))
            ztrue = Z[win]
            refilled = refit_window(Z, SRC, linkx, linky, win)
            zfit = refilled[win]
            ok = np.isfinite(zfit)
            if ok.sum() < span * span * 0.8:
                continue
            err = np.abs(zfit[ok] - ztrue[ok])
            out.append({"span_m": round(span * GRID, 1),
                        "boundary_rough_m": round(rough, 2),
                        "p90_err_m": round(float(np.percentile(err, 90)), 3),
                        "median_err_m": round(float(np.median(err)), 3),
                        "coverage": round(float(ok.mean()), 3)})
            n_win += 1
        k += 1
    # group summary
    groups = {"all": {}}
    for span in sorted({w["span_m"] for w in out}):
        ws = [w for w in out if w["span_m"] == span]
        p90s = sorted(w["p90_err_m"] for w in ws)
        rough = sorted(w["boundary_rough_m"] for w in ws)
        split = rough[len(rough) // 2]
        calm = [w for w in ws if w["boundary_rough_m"] <= 0.5]
        rough_w = [w for w in ws if w["boundary_rough_m"] > 0.5]
        groups[f"span{span}"] = {
            "n": len(ws), "p90_median": round(float(np.median(p90s)), 3),
            "calm(<=0.5m)_n": len(calm),
            "calm_p90_med": round(float(np.median([w["p90_err_m"] for w in calm])), 3) if calm else None,
            "rough_n": len(rough_w),
            "rough_p90_med": round(float(np.median([w["p90_err_m"] for w in rough_w])), 3) if rough_w else None}
    print(f"[{site}] backtest windows: {len(out)}")
    print(json.dumps(groups, ensure_ascii=False, indent=1))
    (PIPE / f"runs/{site}/t09_backtest.json").write_text(
        json.dumps({"windows": out, "groups": groups}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
