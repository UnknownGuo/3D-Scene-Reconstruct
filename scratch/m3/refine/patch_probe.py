"""Train a local patch probe solely on stable 3-D anchors projected into training photos.

Out-of-cell accuracy below refers to agreement with pseudo-labels, not ground truth.
Validation and test images are never training examples. Feature files may be shared
across tiles only when their per-image receipts are identical.
"""

import argparse
import csv
import hashlib
from pathlib import Path

import cv2
import numpy as np

from scratch.m3.photo_surface import cameras, project
from scratch.m3.qa.scene_bundle import frame_table, read
from scratch.m3.refine import terrain_grid, tokens
from scratch.m3.refine.geometry import scene
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest


def setup(root, selection, cache):
    from common import load_config

    cfg = load_config()["project"]
    poses = Path(cfg["stage1_sem"]) / "gate3/poses_local.json"
    folder = root / "semantic"
    frame_table(selection, folder)
    with selection.open() as fp:
        cams = list(cameras(csv.DictReader(fp), load_json(poses)["A"]))
    plan = load_json(cache / "binding.json")
    if (
        plan["split"] != "train"
        or plan["poses"] != digest(poses)
        or plan["code"] != digest(Path(tokens.__file__))
    ):
        raise ValueError("changed feature inputs")
    receipt = load_json(folder / "verified_seg/index.json")["receipts"]
    return cams, digest(cache / "binding.json"), plan["options"], receipt


def cache_record(cam, cache, key, opts, receipt):
    return tokens.read(cache, key, cam, receipt[f"seg_{cam[0]}"], opts)


def directions(uv, cam):
    gi, _, c, rot, k, d, _ = cam
    points = np.asarray(uv, np.float64).reshape(-1, 1, 2)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, 1e-10)
    if hasattr(cv2, "undistortPointsIter"):
        p = cv2.undistortPointsIter(points, k, d, None, None, criteria)[:, 0]
    else:
        p = cv2.undistortPoints(points, k, d, criteria=criteria)[:, 0]
    rays = np.c_[p, np.ones(len(p))] @ rot
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    check, ok = project(c + 30 * rays, cam)
    if not ok.all() or not np.isfinite(rays).all() or np.max(np.abs(check - uv)) > 0.05:
        raise ValueError(f"projection round trip failed {gi}")
    return rays


def eligible(b, g, t, opts):
    raw = b.data
    strong = (raw["evidence_type"] == 1) & (raw["confidence"] >= opts["min_confidence"])
    strong &= (raw["class_view_count"] >= opts["min_views"]) & (
        raw["source_label_id"] == raw["label_id"]
    )
    out = np.zeros(len(strong), np.uint8)
    for start in range(0, len(strong), 200000):
        idx = np.flatnonzero(strong[start : start + 200000]) + start
        p = b.v[b.f[idx]].astype(float).mean(1)
        y, x, inside = terrain_grid.locations(p[:, :2], g)
        well = inside & np.isfinite(t["terrain"][y, x])
        h = p[:, 2] - t["terrain"][y, x]
        lab = raw["label_id"][idx]
        ground = well & (abs(h) <= opts["max_ground_delta_m"]) & np.isin(lab, [2, 4, 5])
        tree = (
            well
            & (h >= opts["min_tree_clearance_m"])
            & (h <= opts["max_tree_height_m"])
            & (lab == 3)
        )
        out[idx] = np.select(
            [lab == 1, ground, tree, lab == 7], [1, 2, 3, 4], default=0
        )
    return out


def query_anchors(cam, shape, rt, trained, opt):
    ny, nx = shape[:2]
    yy, xx = np.indices((ny, nx))
    offsets = np.array(
        [[0, 0], [0.25, 0.25], [0.25, -0.25], [-0.25, 0.25], [-0.25, -0.25]]
    )
    centers = np.c_[xx.ravel(), yy.ravel()] + 0.5
    uv = (centers[:, None] + offsets).reshape(-1, 2) * cam[-1] / [nx, ny]
    rays = directions(uv, cam)
    c = cam[2]
    q = rt.cast_rays(
        np.column_stack((np.broadcast_to(c, rays.shape), rays)).astype(np.float32),
        nthreads=2,
    )
    dist = q["t_hit"].numpy()
    inc = np.abs((q["primitive_normals"].numpy() * rays).sum(1))
    good = (dist <= opt["max_slant_m"]) & (inc >= opt["min_incidence"])
    labels = np.zeros(len(good), np.uint8)
    labels[good] = trained[q["primitive_ids"].numpy()[good]]
    labels = labels.reshape(-1, len(offsets))
    match = (labels == labels[:, 0, None]).sum(axis=1)
    use = np.flatnonzero((labels[:, 0] > 0) & (match >= opt["min_patch_agreement"]))
    rows = use * len(offsets)
    pt = c + rays[rows] * dist[rows, None]
    return use, labels[use, 0], pt


def split(xy, opt):
    ij = np.floor(xy[:, :2] / opt["salt_cell_m"]).astype(np.int64)
    # XY cell, never frame or ray. Vertical samples from a cell stay together.
    return ((ij[:, 0] * 73856093) ^ (ij[:, 1] * 19349663) ^ opt["seed"]) % 5 == 0


def fit(x, labels, xy, opt):
    from sklearn.linear_model import LogisticRegression

    k = len(opt["classes"])
    if (
        set(np.unique(labels)) != set(range(1, k + 1))
        or len(x) != len(labels)
        or len(xy) != len(x)
    ):
        raise ValueError("incomplete anchor classes")
    hold = split(xy, opt)
    if any(
        min(np.bincount(labels[take], minlength=k + 1)[1:]) < opt["min_per_split"]
        for take in (hold, ~hold)
    ):
        raise ValueError("insufficient in-tile anchors")

    def estimator(mask):
        rng = np.random.default_rng(opt["seed"])
        refs = np.concatenate(
            [
                rng.permutation(np.flatnonzero(mask & (labels == c)))[
                    : opt["fit_per_class"]
                ]
                for c in range(1, k + 1)
            ]
        )
        clf = LogisticRegression(
            C=opt["inverse_l2"], max_iter=400, class_weight="balanced", tol=1e-6
        )
        clf.fit(x[refs], labels[refs])
        if clf.n_iter_.max() >= clf.max_iter or not np.array_equal(
            clf.classes_, np.arange(1, k + 1)
        ):
            raise ValueError("failed to fit patch probe")
        return clf, np.bincount(labels[refs], minlength=k + 1)[1:].tolist()

    initial, train_counts = estimator(~hold)
    pred = initial.predict(x[hold])
    counts = np.zeros((k, k), int)
    np.add.at(counts, (labels[hold] - 1, pred - 1), 1)
    clf, total = estimator(np.ones(len(labels), bool))
    report = dict(
        spatial_fit_counts=train_counts,
        spatial_check_matrix=counts.tolist(),
        agreement=(np.diag(counts) / counts.sum(axis=1)).tolist(),
        fit_counts=total,
    )
    return clf.coef_.astype(np.float32), clf.intercept_.astype(np.float32), report


def train(root, selection, cache, options, out):
    import sklearn
    from threadpoolctl import threadpool_limits

    b = read(root / "bound/mesh_manifest.json", root / "semantic")
    grid, t = terrain_grid.load_survey(root / "terrain", b)
    cams, key, opts, receipts = setup(root, selection, cache)
    opt = load_json(options)
    trained = eligible(b, grid, t, opt)
    rt = scene(b.v, b.f)
    total = np.zeros(5, int)
    record = {}
    rows = []
    rng = np.random.default_rng(opt["seed"])
    for i, cam in enumerate(cams):
        gi = cam[0]
        z = cache_record(cam, cache, key, opts, receipts)
        record[str(gi)] = digest(cache / f"{gi}.json")
        pixels, cls, xyz = query_anchors(cam, z.shape, rt, trained, opt)
        total += np.bincount(cls, minlength=5)
        take = np.concatenate(
            [
                rng.permutation(np.flatnonzero(cls == c))[: opt["fit_per_image"]]
                for c in range(1, 5)
            ]
        )
        if len(take):
            pv = pixels[take]
            rows.append(
                (
                    z.reshape(-1, z.shape[-1])[pv],
                    cls[take],
                    xyz[take],
                    pv,
                    np.full(len(pv), gi),
                )
            )
        if (i + 1) % 100 == 0:
            print(i + 1, "anchors", total.tolist(), flush=True)
    x, labels, pts, pix, gi = [np.concatenate(q) for q in zip(*rows)]
    with threadpool_limits(limits=2):
        weights, bias, report = fit(x.astype(float), labels, pts, opt)
    out.mkdir(parents=True, exist_ok=False)
    f = out / "probe.npz"
    np.savez_compressed(
        f,
        weights=weights,
        bias=bias,
        gi=gi,
        token=pix,
        cls=labels,
        points=pts,
        hold=split(pts, opt),
    )
    result = dict(
        version=1,
        code=digest(Path(__file__)),
        cache=key,
        features=record,
        selection=digest(selection),
        sklearn=sklearn.__version__,
        binding=b.binding,
        options=opt,
        terrain=digest(root / "terrain/survey.json"),
        sha256=digest(f),
        samples_sha=hashlib.sha256(x.tobytes()).hexdigest(),
        anchors=total.tolist(),
        report=report,
        notes="Spatially held-out pseudo-label agreement only. Refit on training photographs.",
    )
    publish(out / "probe.json", result)
    print(report)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ["root", "selection", "cache", "options", "out"]:
        ap.add_argument(k, type=Path)
    train(**vars(ap.parse_args()))
