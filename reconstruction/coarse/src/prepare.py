"""Input adapter for a COLMAP reconstruction, aligned face labels, and a declared observation mask."""

import csv
from collections import Counter

import numpy as np
from plyfile import PlyData
from scipy import ndimage as ndi

from common import Grid, Scene, base, ensure, nearest, png, qtiles, read, save, sha


def align_mask(a, grid, g):
    src = Grid(grid)
    ensure(src.shape == a.shape, "mask and grid differ")
    ratio = src.s / g.s
    if (
        np.allclose(src.origin, g.origin)
        and abs(ratio - round(ratio)) < 1.0e-6
        and (int(round(ratio)) * np.array(src.shape) == g.shape).all()
    ):
        k = int(round(ratio))
        return np.repeat(np.repeat(a, k, 0), k, 1)
    r, c = np.indices(g.shape)
    return src.value(a, g.xy(r, c), False)


def input_ok(s):
    u = s.source
    prod = read(u / "product/manifest.json")
    cov = s.path("coverage")
    gridinfo = read(u / "terrain/survey.json")
    cloud = read(s.path("cloud").with_suffix(".json"))
    summary = read(cov / "coverage_summary.json")
    M = np.array(prod["source_to_local"])
    ensure(
        M.shape == (4, 4) and np.isfinite(M).all() and np.allclose(M[3], [0, 0, 0, 1]),
        "invalid rigid frame",
    )
    L = np.load(cov / "coverage_masks.npz")
    ensure(
        prod["classes"] == s.names and prod["unit"] == "m" and prod["up"] == "z",
        "class order/unit/up mismatch",
    )
    ensure(
        np.allclose(M, cloud["matrix"])
        and np.allclose(M[:3, :3].T @ M[:3, :3], np.eye(3), atol=1.0e-5)
        and np.linalg.det(M[:3, :3]) > 0,
        "invalid rigid frame",
    )
    ensure(
        gridinfo["coverage"] == prod["coverage"] == sha(cov / "coverage_masks.npz"),
        "observation mask mismatch",
    )
    ensure(sha(u / "terrain/survey.npz") == gridinfo["sha256"], "terrain mismatch")
    ensure(sha(u / "product/faces.npz") == prod["outputs"]["faces.npz"], "face labels mismatch")
    ensure(
        sha(u / "bound/surface.ply")
        == gridinfo["binding"]["mesh"]
        == read(u / "bound/mesh_manifest.json")["meshes"][s.id]["file_sha256"],
        "mesh mismatch",
    )
    ensure(sha(s.path("cloud")) == cloud["sha256"], "point cloud mismatch")
    with s.path("split").open(encoding="utf-8-sig", newline="") as stream:
        frame_rows = list(csv.DictReader(stream))
    with s.path("csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    stage = read(s.path("dense") / "train_workspace.json")
    ensure(
        stage["donor_pool"] == "train only" and stage["input_csv"] == sha(s.path("csv")),
        "input frames not training only",
    )
    ensure(
        rows == [r for r in frame_rows if r["split"] == "train"]
        and len(set(r["filename"] for r in rows)) == len(rows),
        "split mismatch",
    )
    ensure(
        len(frame_rows) == summary["E_geometry_frames"] and len(rows) == summary["train_frames"],
        "frame count mismatch",
    )
    ensure(
        sha(u / "semantic/verified_seg/index.json") == gridinfo["binding"]["frame_index"],
        "mask receipts mismatch",
    )
    ensure(np.asarray(prod["palette"]).shape == (len(s.names), 3), "invalid palette")
    g = Grid(gridinfo["grid"])
    e = align_mask(L["geometry"], summary["grid"], g)
    core = e & align_mask(L["core"], summary["grid"], g)
    ensure(
        np.isclose(e.sum() * g.s**2, summary["E_geometry_area_m2"])
        and np.isclose(core.sum() * g.s**2, summary["E_geometry_core_area_m2"]),
        "lost observation area",
    )
    ensure(e.any(), "empty effective area")
    info = dict(
        id=s.id,
        grid=g.meta,
        frame=prod["frame"],
        matrix=M,
        source=cloud["sha256"],
        cloud_n=cloud["retained"],
        mesh=gridinfo["binding"]["mesh"],
        faces=prod["faces"],
        labels=prod["outputs"]["faces.npz"],
        mask=prod["coverage"],
        colors=prod["palette"],
        names=s.names,
        split=dict(Counter(x["split"] for x in frame_rows)),
        area_m2=float(e.sum() * g.s**2),
        core_m2=float(core.sum() * g.s**2),
        index=stage["input_csv"],
        config=sha(s.file),
    )
    return g, info, e, core


def load(s):
    g, info, e, core = input_ok(s)
    u = s.source
    print("source OK", info["area_m2"], info["core_m2"], info["split"])
    survey = np.load(u / "terrain/survey.npz")
    z = survey["top"]
    sid = survey["face"]
    data = np.load(u / "product/faces.npz")
    lab = data["label_id"]
    obs = data["evidence_type"]
    ensure(
        z.shape == g.shape
        and sid.shape == g.shape
        and len(lab) == len(obs) == info["faces"]
        and lab.max() < len(s.names),
        "invalid surface mapping",
    )
    valid = (sid >= 0) & np.isfinite(z) & e
    ensure(
        valid.any() and (sid[valid] < len(lab)).all() and lab.min() >= 0,
        "no usable surface or unsupported label/face index",
    )
    raw = survey["terrain"]
    terrain, dist = nearest(raw, np.isfinite(raw) & e)
    terrain = ndi.gaussian_filter(terrain, 0.9)
    grade = terrain.copy()
    h = z - grade
    labels = np.where(valid, lab[sid], 0).astype("u1")
    ev = np.where(valid, obs[sid], 0).astype("u1")
    v0 = data["vehicle_candidate_id"] if "vehicle_candidate_id" in data else np.zeros(lab.size, "i4")
    bid = data["building_instance_id"] if "building_instance_id" in data else np.zeros(lab.size, "i4")
    ensure(v0.shape == bid.shape == lab.shape == obs.shape, "inconsistent face attributes")
    cars = np.where(valid, v0[sid], 0).astype("i4")
    bodies = np.where(valid, bid[sid], 0).astype("i4")
    info.update(
        mesh_coverage=float(valid.sum() * g.s * g.s),
        mesh_core=float((valid & core).sum() * g.s * g.s),
        vehicle_seeds=int(len(np.unique(v0[v0 > 0]))),
        building_seeds=int(len(np.unique(bid[bid > 0]))),
    )
    # Verify registration using 2D topmost faces, without reapplying the transform to an aligned surface.
    ply = PlyData.read(u / "bound/surface.ply", known_list_len={"face": {"vertex_indices": 3}})
    fs = ply["face"].data["vertex_indices"]
    v = ply["vertex"].data
    ensure(len(fs) == info["faces"], "face count mismatch")
    r, c = np.where(valid)
    stride = max(1, len(r) // 8000)
    r = r[::stride]
    c = c[::stride]
    ix = fs[sid[r, c]]
    p = np.stack([v[k][ix] for k in "xyz"], 2)
    M = np.asarray(info["matrix"])
    px = p @ M[:3, :3].T + M[:3, 3]
    q = np.c_[g.xy(r, c), z[r, c]]
    b = px[:, 1] - px[:, 0]
    d = px[:, 2] - px[:, 0]
    n = np.cross(b, d)
    err = abs(((q - px[:, 0]) * n).sum(1)) / np.maximum(np.linalg.norm(n, axis=1), 1e-14)
    ensure(
        np.all(np.isfinite(err)) and (np.linalg.norm(n, axis=1) > 1e-14).all(),
        "invalid alignment sample",
    )
    info["alignment_p99"] = np.percentile(err, 99)
    print("mapped to face plane", qtiles(err))
    ensure(info["alignment_p99"] < 0.005, "unexpected height frame")
    info["height_range"] = qtiles(h[valid])
    print("grid", g.shape, info["mesh_coverage"], info["mesh_core"], info["height_range"])
    for cl in range(len(s.names)):
        a = valid & (labels == cl)
        print(cl, round(a.sum() * g.s * g.s), qtiles(h[a]))
    np.savez(
        s.work / "base.npz",
        valid=valid,
        e=e,
        core=core,
        top=z,
        face=sid,
        up=survey["up"],
        terrain=grade,
        near=(dist * g.s).astype("f"),
        height=h,
        observed=survey["observed_ground"],
        label=labels,
        evidence=ev,
        cars=cars,
        buildings=bodies,
    )
    save(s.work / "evidence.json", info)
    a = np.array(info["colors"], "u1")[labels]
    a[~valid] = [243, 245, 246]
    a[e & ~valid] = [215, 222, 229]
    png(s.work / "labels.png", a[::-1])


def clouds(s):
    g, a = base(s)
    info = s.evidence()
    M = np.asarray(info["matrix"])
    cloud = PlyData.read(s.path("cloud"))["vertex"].data
    out = s.work / "points"
    out.mkdir(exist_ok=True)
    ensure(len(cloud) == info["cloud_n"], "point-count receipt mismatch")
    lim = 1500000
    ztop = np.full(g.shape, -np.inf, "f")
    zlow = np.full(g.shape, np.inf, "f")
    cnt = np.zeros(g.shape, "i4")
    leaf = np.zeros_like(cnt)
    rgb = np.zeros((*g.shape, 3), "i4")
    high = np.zeros_like(cnt)
    flat = 0
    data = []
    for j, i in enumerate(range(0, len(cloud), lim)):
        v = cloud[i : i + lim]
        pp = (np.stack([v[k] for k in "xyz"], 1) @ M[:3, :3].T + M[:3, 3]).astype("f4")
        rc = g.rc(pp[:, :2])
        sel = np.flatnonzero(g.valid(rc))
        sel = sel[a["e"][tuple(rc[sel].T)]]
        p = pp[sel]
        c = np.stack([v[k][sel] for k in ("red", "green", "blue")], 1)
        n = np.abs(v["nz"][sel])
        r, x = rc[sel].T
        h = p[:, 2] - a["terrain"][r, x]
        near = (h > -3) & (h < 120)
        p, c, n, r, x, h = [y[near] for y in [p, c, n, r, x, h]]
        yx = (r, x)
        R, G, B = c.astype("f").T
        greenness = (2 * G - R - B) / (R + G + B + 6)
        green = (greenness > 0.084) & (G > R * 0.94) & (G > B * 1.045) & (G > 16)
        canopy = (h >= 1.45) & (h < 27)
        np.add.at(cnt, yx, 1)
        for k in range(3):
            np.add.at(rgb[:, :, k], yx, c[:, k])
        np.add.at(leaf, yx, (green & canopy).astype(int))
        np.add.at(high, yx, canopy.astype(int))
        np.maximum.at(ztop, yx, p[:, 2])
        np.minimum.at(zlow, yx, p[:, 2])
        path = out / ("%04d.npz" % j)
        np.savez(path, p=p, rgb=c, nz=n.astype("f2"), green=green, rc=np.stack(yx, axis=1).astype("i4"))
        data.append(path.name)
        flat += len(p)
        if j % 8 == 0:
            print("cloud chunk", j, len(p), flat)
    rgb = np.clip(rgb / np.maximum(cnt[:, :, None], 1), 0, 255).astype("u1")
    print("point count", flat, "in E", cnt.astype(bool).sum(), "green points", leaf.sum())
    np.savez(s.work / "cloud.npz", cnt=cnt, high=high, leaf=leaf, rgb=rgb, maxz=ztop, minz=zlow)
    info["point_sources"] = data
    info["cloud_read"] = len(cloud)
    info["cloud_kept"] = flat
    save(s.work / "evidence.json", info)
    rgb[cnt == 0] = [243, 245, 246]
    png(s.work / "colors.png", rgb[::-1])


if __name__ == "__main__":
    s = Scene()
    load(s)
    clouds(s)
