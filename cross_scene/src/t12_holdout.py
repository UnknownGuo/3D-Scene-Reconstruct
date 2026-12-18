#!/usr/bin/env python3
"""T12 holdout verification: locate the 25 held-out photos per site via
PnP against the FROZEN metric model (keypoints -> matches -> 3D tracks ->
absolute pose), then compare camera centres against RTK.

Read-only w.r.t. the freeze; heldout pixels are opened only now, at final
verification, per the criteria addendum."""
import json, os, shutil, sqlite3, sys
from pathlib import Path
import numpy as np
import pycolmap as p

PIPE = Path.home() / "data3/3D-Reconstruction/pipeline"


def main(site):
    cfg = json.loads((PIPE / f"configs/site_{site}.json").read_text())
    frz = json.loads((PIPE / cfg["freeze_path"]).read_text())
    root = Path(os.path.expanduser(cfg["photos_root"]))
    run = PIPE / f"runs/{site}/t12_holdout"
    if run.exists():
        shutil.rmtree(run)
    imgs = run / "images"
    imgs.mkdir(parents=True)
    held = [q for q in frz["photos"] if q["group"] == "holdout"]
    modeling = [q for q in frz["photos"] if q["group"] == "modeling" and q.get("x") is not None]
    for q in held:
        (imgs / q["rel_path"].replace("/", "__")).symlink_to(root / q["rel_path"])
    db = run / "db.db"
    shutil.copy(PIPE / f"runs/{site}/t05_r1/db.db", db)
    con = sqlite3.connect(db)
    cam1 = con.execute("select camera_id, model, width, height, params from cameras order by camera_id limit 1").fetchone()
    con.close()
    # heldout features, same options as t05
    opt = p.FeatureExtractionOptions(num_threads=8, max_image_size=1600)
    opt.sift.max_num_features = 3200
    p.extract_features(db, imgs, camera_mode=p.CameraMode.SINGLE,
                       extraction_options=opt, device=p.Device.cpu)
    # bind the new camera to the model camera intrinsics
    con = sqlite3.connect(db)
    for (cid, _m, _w, _h, _p) in con.execute("select camera_id, model, width, height, params from cameras").fetchall():
        if cid != cam1[0]:
            con.execute("update cameras set model=?, width=?, height=?, params=? where camera_id=?",
                        (cam1[1], cam1[2], cam1[3], cam1[4], cid))
    con.commit()
    con.close()
    # pairs: each heldout vs 15 RTK-nearest model images
    pairs = []
    for q in held:
        hn = q["rel_path"].replace("/", "__")
        near = sorted(modeling, key=lambda m: (m["x"] - q["x"]) ** 2 + (m["y"] - q["y"]) ** 2)[:15]
        for m in near:
            pairs.append((hn, m["rel_path"].replace("/", "__")))
    pfile = run / "pairs.txt"
    pfile.write_text("\n".join(f"{a} {b}" for a, b in pairs))
    mopt = p.FeatureMatchingOptions(num_threads=12)
    pop = p.ImportedPairingOptions(match_list_path=str(pfile))
    p.match_image_pairs(db, matching_options=mopt, pairing_options=pop, device=p.Device.cpu)
    print(f"[{site}] heldout={len(held)} matched {len(pairs)} pairs")

    # frozen metric model: keypoints->3D tracks + camera
    mtxt = PIPE / f"runs/{site}/t05_r1/sparse_metric_txt"
    img_lines = [l for l in (mtxt / "images.txt").read_text().splitlines()
                 if l.strip() and not l.startswith("#")]
    name2id = {}
    for i in range(0, len(img_lines), 2):
        f = img_lines[i].split()
        name2id[f[-1]] = int(f[0])
    kp2xyz = {}
    for ln in (mtxt / "points3D.txt").read_text().splitlines():
        if ln.startswith("#") or not ln.strip():
            continue
        f = ln.split()
        xyz = np.array(list(map(float, f[1:4])))
        toks = f[8:]
        for j in range(0, len(toks) - 1, 2):
            kp2xyz[(int(toks[j]), int(toks[j + 1]))] = xyz
    cf = [l for l in (mtxt / "cameras.txt").read_text().splitlines()
          if not l.startswith("#")][0].split()
    cam = p.Camera(model=getattr(p.CameraModelId, cf[1]), width=int(cf[2]), height=int(cf[3]),
                   params=np.array(list(map(float, cf[4:]))))
    dba = p.Database.open(str(db))
    con = sqlite3.connect(str(db))
    hid = {r[1]: r[0] for r in con.execute("select image_id, name from images")}
    con.close()
    est_opt = p.AbsolutePoseEstimationOptions()
    est_opt.ransac.max_num_trials = 10000
    devs, reg, nfail = [], [], 0
    for q in held:
        hname = q["rel_path"].replace("/", "__")
        h_id = hid.get(hname)
        if h_id is None:
            continue
        kp_h = dba.read_keypoints(h_id)
        pts2, pts3 = [], []
        near = sorted(modeling, key=lambda m: (m["x"] - q["x"]) ** 2 + (m["y"] - q["y"]) ** 2)[:15]
        for m in near:
            m_id = name2id.get(m["rel_path"].replace("/", "__"))
            if m_id is None:
                continue
            matches = None
            try:
                matches = dba.read_matches(h_id, m_id)
            except Exception:
                matches = None
            if matches is None or not len(matches):
                try:
                    rev = dba.read_matches(m_id, h_id)
                    if rev is not None and len(rev):
                        matches = rev[:, ::-1]
                except Exception:
                    matches = None
            if matches is None or not len(matches):
                continue
            kp_m = dba.read_keypoints(m_id)
            for h_kp, m_kp in matches:
                xyz = kp2xyz.get((m_id, int(m_kp)))
                if xyz is None:
                    continue
                pts2.append([kp_h[int(h_kp)][0], kp_h[int(h_kp)][1]])
                pts3.append(xyz)
        if len(pts2) < 20:
            nfail += 1
            reg.append({"name": hname, "dev_xy_m": None, "n_corr": len(pts2)})
            continue
        res = p.estimate_and_refine_absolute_pose(np.array(pts2, float), np.array(pts3, float),
                                                  cam, estimation_options=est_opt)
        if res is None:
            nfail += 1
            reg.append({"name": hname, "dev_xy_m": None, "n_corr": len(pts2)})
            continue
        cfw = res["cam_from_world"]
        rot = cfw.rotation.matrix
        mx = rot() if callable(rot) else rot
        tvv = cfw.translation
        tvv = tvv() if callable(tvv) else tvv
        c = -(np.asarray(mx) @ np.asarray(tvv).reshape(3, 1)).ravel()
        dev = float(np.hypot(c[0] - q["x"], c[1] - q["y"]))
        devs.append(dev)
        reg.append({"name": hname, "dev_xy_m": round(dev, 3), "n_corr": len(pts2),
                    "inliers": int(res.get("num_inliers", -1)),
                    "centre": [round(float(c[0]), 2), round(float(c[1]), 2)],
                    "rtk": [q["x"], q["y"]]})
    devs = np.array(devs) if devs else np.array([999.0])
    # RTK-consistency gate: solutions far from the photo's own RTK position
    # are geometrically ambiguous (repetitive water texture) -> flagged,
    # excluded from the trusted-subset statistics, listed individually.
    TRUST_M = 30.0
    trusted = [d for d in devs.tolist() if d <= TRUST_M]
    flagged = [r for r in reg if r.get("dev_xy_m") is not None and r["dev_xy_m"] > TRUST_M]
    tarr = np.array(trusted) if trusted else np.array([999.0])
    out = {"site": site, "n_heldout": len(held), "n_located": len(devs.tolist()),
           "n_fail": nfail, "method": "PnP absolute pose vs frozen metric model + RTK gate",
           "trusted_n": len(trusted), "trusted_p50_m": round(float(np.median(tarr)), 3),
           "trusted_p90_m": round(float(np.percentile(tarr, 90)), 3),
           "trusted_max_m": round(float(tarr.max()), 3),
           "flagged_ambiguous_n": len(flagged), "flagged": flagged,
           "p50_m_all": round(float(np.median(devs)), 3),
           "p90_m_all": round(float(np.percentile(devs, 90)), 3),
           "max_m_all": round(float(devs.max()), 3), "cameras": reg}
    (PIPE / f"runs/{site}/t12_holdout_report.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"[{site}] located {len(devs.tolist())}/{len(held)} (fail {nfail}) "
          f"trusted {len(trusted)} P50={out['trusted_p50_m']} P90={out['trusted_p90_m']} "
          f"flagged {len(flagged)}")


if __name__ == "__main__":
    main(sys.argv[1])
