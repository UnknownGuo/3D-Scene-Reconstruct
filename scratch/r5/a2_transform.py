#!/usr/bin/env python3
"""R5-A2: independent check of the COLMAP <-> project-local rigid transform."""
import csv
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "pipeline"))
import colmap_io  # noqa: E402

MODEL = "/home/guo/data2/colmap_dense/colmap80_2048/sparse"
POSES = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem/gate3/poses_local.json"
OUT = os.path.join(REPO, "runs", "r5", "A2")
REG = np.array([-4.5, 339.0, -27.5])
REG_EXPECTED = np.array([261.412, 90.439, -27.484])


def kabsch(P, Q):
    """Fit Q ~= R @ P + t (column vectors)."""
    pc = P.mean(0); qc = Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    t = qc - R @ pc
    return R, t


def angle_deg(Ra, Rb):
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def main():
    os.makedirs(OUT, exist_ok=True)
    m = colmap_io.ColmapModel.load(MODEL)
    poses = json.load(open(POSES))
    # The 1451-frame model is region A; region B has 214 duplicate basenames
    # and must not overwrite A entries.
    local = poses["A"]["frames"]
    names = sorted(set(m.by_name) & set(local))
    missing_model = sorted(set(m.by_name) - set(local))
    missing_local = sorted(set(local) - set(m.by_name))
    Cc = np.array([m.pose(m.by_name[n])[2] for n in names])
    Cl = np.array([local[n]["C"] for n in names])
    R, t = kabsch(Cc, Cl)
    pred = (R @ Cc.T).T + t
    center_err = np.linalg.norm(pred - Cl, axis=1)
    # orientation: local R_wc = R_wc_colmap @ R.T under column-vector convention
    ang = []
    for n in names:
        Rm = m.pose(m.by_name[n])[0]
        Rl = np.array(local[n]["R_wc"])
        ang.append(angle_deg(Rm @ R.T, Rl))
    ang = np.array(ang)
    # chain values from the pose file, if present
    chain = poses.get("A", {})
    chain_R = np.array(chain.get("chain_R", np.eye(3)))
    chain_t = np.array(chain.get("chain_t", np.zeros(3)))
    reg = R @ REG + t
    # variants
    variants = {
        "identity": REG.copy(),
        "transpose_only": R.T @ REG,
        "double_transform": R @ (R @ REG + t) + t,
        "inverse_transform": R.T @ (REG - t),
    }
    # deterministic holdout: every 11th sorted name
    hold = np.zeros(len(names), bool)
    hold[::11] = True
    R2, t2 = kabsch(Cc[~hold], Cl[~hold])
    pred2 = (R2 @ Cc[hold].T).T + t2
    hold_err = np.linalg.norm(pred2 - Cl[hold], axis=1)
    hold_ang = np.array([angle_deg(m.pose(m.by_name[n])[0] @ R2.T,
                                    np.array(local[n]["R_wc"])) for n in np.array(names)[hold]])
    rec = {
        "paired": len(names), "missing_model": len(missing_model),
        "missing_local": len(missing_local),
        "direct_center_distance_m": {
            "p50": round(float(np.median(np.linalg.norm(Cl - Cc, axis=1))), 3),
            "min": round(float(np.min(np.linalg.norm(Cl - Cc, axis=1))), 3),
            "max": round(float(np.max(np.linalg.norm(Cl - Cc, axis=1))), 3)},
        "fit_R": R.round(12).tolist(), "fit_t": t.round(6).tolist(),
        "det_R": round(float(np.linalg.det(R)), 12),
        "center_residual_m": {"p50": round(float(np.percentile(center_err, 50)), 9),
                             "p90": round(float(np.percentile(center_err, 90)), 9),
                             "max": round(float(center_err.max()), 9)},
        "orientation_residual_deg": {"p50": round(float(np.percentile(ang, 50)), 9),
                                     "p90": round(float(np.percentile(ang, 90)), 9),
                                     "max": round(float(ang.max()), 9)},
        "chain_R": chain_R.round(12).tolist(), "chain_t": chain_t.round(6).tolist(),
        "chain_vs_fit_R_max_abs": round(float(np.abs(chain_R - R).max()), 12),
        "chain_vs_fit_t_max_abs": round(float(np.abs(chain_t - t).max()), 9),
        "regression_point_colmap": REG.tolist(),
        "regression_point_local_fit": reg.round(6).tolist(),
        "regression_point_expected": REG_EXPECTED.tolist(),
        "regression_error_m": round(float(np.linalg.norm(reg - REG_EXPECTED)), 6),
        "variants": {k: [round(float(x), 3) for x in v] for k, v in variants.items()},
        "holdout": {"n": int(hold.sum()),
                    "center_p50_p90_max": [round(float(np.percentile(hold_err, q)), 9) for q in (50, 90, 100)],
                    "orientation_p50_p90_max_deg": [round(float(np.percentile(hold_ang, q)), 9) for q in (50, 90, 100)]},
    }
    json.dump(rec, open(os.path.join(OUT, "transform.json"), "w"), ensure_ascii=False, indent=2)
    with open(os.path.join(OUT, "camera_pairs.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["filename", "global_index", "split",
                                       "colmap_x", "colmap_y", "colmap_z",
                                       "local_x", "local_y", "local_z", "residual_m"])
        for i, n in enumerate(names):
            l = local[n]
            w.writerow([n, l.get("global_index", ""), l.get("split", ""),
                        *[round(float(x), 6) for x in Cc[i]],
                        *[round(float(x), 6) for x in Cl[i]],
                        round(float(center_err[i]), 9)])
    print(json.dumps(rec, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
