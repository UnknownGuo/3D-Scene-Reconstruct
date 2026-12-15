"""Equal-direction voting for elevated conflict faces, from training photographs only."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import softmax

from scratch.m3.qa.scene_bundle import read
from scratch.m3.refine import elevated, appearance, patch_probe, terrain_grid
from scratch.m3.refine.geometry import scene
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest


def bilinear(a, coord):
    u, v = coord.T
    x, y = np.floor(coord).astype(int).T
    du, dv = (u - x)[:, None], (v - y)[:, None]
    if (
        np.any(x < 0)
        or np.any(y < 0)
        or np.any(x + 1 >= a.shape[1])
        or np.any(y + 1 >= a.shape[0])
    ):
        raise ValueError("patch outside image")
    return (a[y, x] * (1 - du) + a[y, x + 1] * du) * (1 - dv) + (
        a[y + 1, x] * (1 - du) + a[y + 1, x + 1] * du
    ) * dv


def aggregate(sums, n, opt):
    if (
        sums.shape != (*n.shape, 4)
        or np.min(n, initial=0) < 0
        or not np.allclose(sums.sum(axis=-1), n, atol=0.0001)
    ):
        raise ValueError("inconsistent class scores")
    avg = sums / np.maximum(n[..., None], 1)
    support = (avg >= opt["min_sector_score"]).sum(1)
    score = avg.sum(1) / np.maximum((n > 0).sum(1), 1)[:, None]
    return dict(
        sightlines=n.sum(1, dtype=np.int32),
        sectors=(n > 0).sum(1, dtype=np.uint8),
        positive=support.astype(np.uint8),
        score=score.astype(np.float32),
    )


def decide(stats, z, opt):
    """The probe can suggest a label, but cannot certify an observed surface."""
    sufficient = (
        (stats["sightlines"][:, None] >= opt["min_sightlines"])
        & (stats["positive"] >= opt["min_sector_count"])
        & (stats["score"] >= opt["min_score"])
    )
    green = z["positive"] / np.maximum(1, z["views"])
    wall = (
        sufficient[:, 0]
        & z["near_wall"]
        & (z["height"] >= opt["min_structure_height_m"])
        & ((z["nz"] <= opt["max_wall_abs_nz"]) | z["roof"])
        & (z["wall_votes"] >= 1)
        & (z["wood_votes"] == 0)
        & (green <= opt["max_green_fraction_wall"])
    )
    tree = (
        sufficient[:, 2]
        & (z["height"] <= opt["max_tree_height_m"])
        & ~z["roof"]
        & (z["wall_votes"] == 0)
        & (z["rough"] | z["near_tree"])
        & (
            (z["wood_votes"] > 0)
            | ((green >= opt["min_green_fraction_tree"]) & (z["excess"] > 0))
        )
    )
    if (tree & wall).any():
        raise ValueError("overlapping proposals")
    return np.select([wall, tree], [1, 3], default=0).astype(np.uint8)


def measure(b, faces, cams, cache, key, opts, receipts, probe, model, opt):
    xyz = b.v[b.f[faces]].astype(float)
    normal = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    pts = xyz.mean(axis=1)
    rt = scene(b.v, b.f)
    tree = cKDTree(pts)
    k = len(faces)
    sums = np.zeros((k, 7, 4), np.float32)
    n = np.zeros((k, 7), np.uint16)
    w, bias = model["weights"], model["bias"]
    spec = probe["options"]
    if (
        w.shape != (4, opts["dim"])
        or bias.shape != (4,)
        or spec["classes"] != ["building", "ground", "tree", "vehicle"]
    ):
        raise ValueError("probe vocabulary/feature mismatch")
    for pos, cam in enumerate(cams):
        gi, _, c, *_, wh = cam
        if probe["features"][str(gi)] != digest(cache / f"{gi}.json"):
            raise ValueError("stale feature set")
        z = patch_probe.cache_record(cam, cache, key, opts, receipts)
        index = np.asarray(tree.query_ball_point(c, spec["max_slant_m"]), int)
        if not len(index):
            continue
        uv, inframe = patch_probe.project(pts[index], cam)
        grid = np.array(z.shape[1::-1])
        p = uv * grid / wh - 0.5
        margin = opt["grid_edge"]
        ok = inframe & np.all((p >= margin) & (p < grid - 1 - margin), axis=1)
        j = index[ok]
        if not len(j):
            continue
        xy = p[ok]
        vec = c - pts[j]
        unit = vec / np.linalg.norm(vec, axis=1, keepdims=True)
        visible = np.abs((unit * normal[j]).sum(1)) >= spec["min_incidence"]
        ray = np.column_stack((pts[j], vec)).astype(np.float32)
        visible &= ~rt.test_occlusions(
            ray, tnear=1e-4, tfar=0.99999, nthreads=3
        ).numpy()
        if not visible.any():
            continue
        j, xy, unit = j[visible], xy[visible], unit[visible]
        logits = z.astype(np.float32) @ w.T + bias
        prob = softmax(bilinear(logits, xy), axis=1)
        az = np.arctan2(unit[:, 1], unit[:, 0]) % (2 * np.pi)
        sec = np.floor(az * (3 / np.pi)).astype(int) % 6
        sec[unit[:, 2] > opt["zenith_cos"]] = 6
        sums[j, sec] += prob
        n[j, sec] += 1
        if (pos + 1) % 100 == 0:
            print(pos + 1, int(n.sum()), "sightlines", flush=True)
    return aggregate(sums, n, opt)


def run(root, selection, cache, options, out):
    b = read(root / "bound/mesh_manifest.json", root / "semantic")
    g, t = terrain_grid.load_survey(root / "terrain", b)
    checked = elevated.load(root, b, g, t)
    ids = checked["changed_faces"]
    cams, key, opts, receipts = patch_probe.setup(root, selection, cache)
    info = root / "probe/probe.json"
    probe = load_json(info)
    data = root / "probe/probe.npz"
    if (
        probe["binding"] != b.binding
        or probe["cache"] != key
        or probe["selection"] != digest(selection)
        or probe["sha256"] != digest(data)
        or probe["terrain"] != digest(root / "terrain/survey.json")
        or probe["code"] != digest(Path(patch_probe.__file__))
    ):
        raise ValueError("wrong fitted probe")
    opt = load_json(options)
    with np.load(data) as fit:
        stats = measure(b, ids, cams, cache, key, opts, receipts, probe, fit, opt)
    earlier = appearance.load(
        root / "appearance", root / "canopy2", root / "terrain", b
    )
    with np.load(root / "elevated/audit.npz") as z:
        pred = decide(stats, z, opt)
        area = z["area"]
    updated = elevated.derive(earlier, t, ids, pred)
    counts = np.zeros((4, 4), int)
    np.add.at(counts, (checked["label_id"][ids], pred), 1)
    out.mkdir(parents=True, exist_ok=False)
    dst = out / "vote.npz"
    np.savez_compressed(dst, face=ids, prediction=pred, **stats, **updated)
    report = dict(
        n=len(ids),
        sightlines=int(stats["sightlines"].sum()),
        comparison=counts.tolist(),
        m2=np.bincount(pred, weights=area, minlength=4).tolist(),
        crown_m2=float(updated["crown"].sum() * g["step"] ** 2),
    )
    publish(
        out / "vote.json",
        dict(
            binding=b.binding,
            probe=digest(info),
            sha256=digest(dst),
            elevation=digest(root / "elevated/audit.json"),
            summary=report,
            options=opt,
            code=digest(Path(__file__)),
            note="Model scores are not calibrated probabilities. Revised labels are inferred.",
        ),
    )
    print(report)


def load(root, b, g, t):
    info = load_json(root / "patch/vote.json")
    file = root / "patch/vote.npz"
    if (
        info["binding"] != b.binding
        or digest(file) != info["sha256"]
        or info["probe"] != digest(root / "probe/probe.json")
        or info["elevation"] != digest(root / "elevated/audit.json")
    ):
        raise ValueError("changed contextual vote")
    prior = appearance.load(root / "appearance", root / "canopy2", root / "terrain", b)
    ids = elevated.load(root, b, g, t)["changed_faces"]
    with np.load(file) as z, np.load(root / "elevated/audit.npz") as ctx:
        pred = decide(z, ctx, info["options"])
        output = elevated.derive(prior, t, ids, pred)
        for k, v in dict(output, face=ids, prediction=pred).items():
            if not np.array_equal(z[k], v):
                raise ValueError("altered patch vote " + k)
    return dict(output, changed_faces=ids)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "selection", "cache", "options", "out"):
        ap.add_argument(k, type=Path)
    run(**vars(ap.parse_args()))
