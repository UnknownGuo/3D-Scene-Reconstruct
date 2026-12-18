#!/usr/bin/env python3
"""T05: sparse SfM for one site's frozen modeling pool (CPU pycolmap).

Steps: symlink modeling photos -> extract features (1600 px) ->
exhaustive match -> incremental mapping (seed 73) -> export model ->
similarity-align to RTK local frame (every 4th camera held out of the
fit) -> write metric model + alignment report.
"""
import json, math, os, sys, time
from pathlib import Path

import pycolmap as p

PIPE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).parent))


def main(site: str, run_id: str):
    cfg = json.loads((PIPE / f"configs/site_{site}.json").read_text())
    frz = json.loads((PIPE / cfg["freeze_path"]).read_text())
    modeling = [q for q in frz["photos"] if q["group"] == "modeling"]
    root = Path(os.path.expanduser(cfg["photos_root"]))
    out = PIPE / cfg["output_root"] / run_id
    imgs = out / "images"
    imgs.mkdir(parents=True, exist_ok=True)
    for q in modeling:
        dst = imgs / q["rel_path"].replace("/", "__")
        if not dst.exists():
            dst.symlink_to(root / q["rel_path"])
    db = out / "db.db"
    t0 = time.monotonic()
    import sqlite3
    have_kp = have_mat = False
    if db.exists():
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        have_kp = con.execute("select count(*) from keypoints").fetchone()[0] >= len(modeling)
        have_mat = con.execute("select count(*) from matches").fetchone()[0] > 0
        con.close()
    if not have_kp:
        opt = p.FeatureExtractionOptions(num_threads=8, max_image_size=1600)
        opt.sift.max_num_features = 3200
        p.extract_features(db, imgs, camera_mode=p.CameraMode.SINGLE, extraction_options=opt, device=p.Device.cpu)
    t1 = time.monotonic()
    if not have_mat:
        p.match_exhaustive(db, matching_options=p.FeatureMatchingOptions(num_threads=12), device=p.Device.cpu)
    t2 = time.monotonic()
    inc = p.IncrementalPipelineOptions()
    inc.num_threads = 8
    inc.random_seed = 73
    models = p.incremental_mapping(db, imgs, out / "sparse", options=inc)
    t3 = time.monotonic()
    rec = {"site": site, "run_id": run_id, "n_modeling": len(modeling),
           "t_extract_s": round(t1 - t0, 1), "t_match_s": round(t2 - t1, 1), "t_map_s": round(t3 - t2, 1)}
    best_i, best = None, None
    for i, m in models.items():
        if best is None or m.num_reg_images() > best.num_reg_images():
            best_i, best = i, m
    if best is None:
        (out / "result.json").write_text(json.dumps({**rec, "error": "no model"}, ensure_ascii=False))
        print("T05 FAIL: no model", rec)
        return 1
    (out / "sparse_best_txt").mkdir(parents=True, exist_ok=True)
    best.write_text(str(out / "sparse_best_txt"))
    rec.update({"model_index": best_i, "num_reg": best.num_reg_images(),
                "num_points3D": best.num_points3D(),
                "mean_reproj_px": best.compute_mean_reprojection_error()})
    # registration status per image
    reg_names = {im.name for im in best.images.values()}
    all_names = {q["rel_path"].replace("/", "__") for q in modeling}
    unreg = sorted(all_names - reg_names)
    rec["unregistered"] = unreg

    # similarity alignment: cameras -> RTK local x/y, hold out every 4th
    frz_pos = {q["rel_path"].replace("/", "__"): (q["x"], q["y"], q.get("rel_alt")) for q in modeling}
    cams, rtk = [], []
    held = []
    for k, im in best.images.items():
        name = im.name
        if name not in frz_pos:
            continue
        pose = im.cam_from_world().inverse()
        t = pose.translation
        cams.append([t[0], t[1], t[2]])
        rtk.append([frz_pos[name][0], frz_pos[name][1], frz_pos[name][2] or 0.0])
        held.append((k, False) if (len(cams) - 1) % 4 != 0 else (k, True))
    rec["n_cams_aligned"] = len(cams)
    rec["n_cams_held_out"] = sum(1 for _, h in held if h)
    if len(cams) >= 6:
        import numpy as np
        A = np.array(cams); B = np.array(rtk)
        # umeyama similarity (uniform scale, no reflection)
        def umeyama(A, B):
            ca, cb = A.mean(0), B.mean(0)
            Da, Db = A - ca, B - cb
            cov = (Db.T @ Da) / len(A)
            U, D, Vt = np.linalg.svd(cov)
            S = np.eye(3)
            if np.linalg.det(U) * np.linalg.det(Vt) < 0:
                S[2, 2] = -1
            R = U @ S @ Vt
            var = (Da ** 2).sum() / len(A)
            sc = np.trace(np.diag(D) @ S) / var
            return R, sc, cb - sc * R @ ca, ca
        fit_idx = [i for i, (_, h) in enumerate(held) if not h]
        R, sc, tvec, ca = umeyama(A[fit_idx], B[fit_idx])
        pred = (sc * (R @ A.T)).T + tvec
        def resid(idx):
            d = np.linalg.norm(pred[idx] - B[idx], axis=1)
            return {"p50_m": round(float(np.median(d)), 3),
                    "p90_m": round(float(np.percentile(d, 90)), 3), "n": len(idx)}
        rec["alignment"] = {"scale": round(float(sc), 5),
                            "fit_residual": resid(fit_idx),
                            "heldout_residual": resid([i for i, (_, h) in enumerate(held) if h])}
        # save metric transform + transformed model text
        np.save(out / "metric_transform.npy", {"R": R, "scale": sc, "t": tvec})
        (out / "alignment.json").write_text(json.dumps(
            {"R": R.tolist(), "scale": float(sc), "t": tvec.tolist(),
             "fit_residual": rec["alignment"]["fit_residual"],
             "heldout_residual": rec["alignment"]["heldout_residual"]}, indent=1))
    (out / "result.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1))
    print("T05 RESULT", json.dumps(rec, ensure_ascii=False)[:600])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
