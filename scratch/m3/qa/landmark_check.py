"""Compare held-out landmarks and their actual camera sightlines with locked surfaces.

No ICP or candidate-dependent point rejection. Nearest-surface residual is
reported on every selected point. First-hit error is conditional on a hit
and its denominator and misses are always reported.
"""

import argparse
import json
from pathlib import Path
import numpy as np
from scratch.m3.refine.geometry import grid_data, contains, stats, scene
from scratch.m3.train_workspace import digest


def load_tracks(folder):
    meta = json.loads((folder / "landmarks.json").read_text())
    path = folder / "landmarks.npz"
    if meta["sha256"] != digest(path):
        raise ValueError("landmarks changed")
    with np.load(path) as z:
        a = {k: z[k] for k in z.files}
    n = meta["retained"]
    idx = a["track"]
    split = meta["meta"]["split"]
    if (
        split not in ("val", "test")
        or not n
        or len(idx) < 3 * n
        or a["xyz"].shape != (n, 3)
        or (idx < 0).any()
        or (idx >= n).any()
        or not np.array_equal(np.bincount(idx), a["n_views"])
        or (a["n_views"] < 3).any()
        or len(np.unique(np.stack([idx, a["gi"]], axis=1), axis=0)) != len(idx)
        or not np.isin(a["gi"], meta["meta"]["indices"]).all()
        or (a["gi"] % 10 != {"val": 5, "test": 0}[split]).any()
        or any(not np.isfinite(v).all() for v in a.values())
        or not np.allclose(np.linalg.norm(a["ray"], axis=1), 1.0, atol=1e-7)
    ):
        raise ValueError("invalid landmark set")
    return a, meta


def regions(xyz, mat, coverage, l1, selection, rois=None):
    grid, mask = grid_data(coverage)
    labels = {k: contains(xyz[:, :2], grid, b) for k, b in mask.items()}
    if not np.array_equal(labels["EC"] | labels["outside"], labels["E"]):
        raise ValueError("region accounting drift")
    # L1 stores [x0,x1,y0,y1]. frames.freeze reshuffles L2 to [x0,y0,x1,y1] before serialization.
    colmap = (xyz - mat[:3, 3]) @ mat[:3, :3]
    x0, x1, y0, y1 = json.loads(l1.read_text())["L1"]["bbox"]
    u0, v0, u1, v1 = json.loads(selection.read_text())["bbox_colmap_xyxy"]
    if not (x0 < x1 and y0 < y1 and u0 < u1 and v0 < v1):
        raise ValueError("bad regional bounds")

    def inside(xy, low, high):
        return ((xy >= low) & (xy < high)).all(axis=1)

    labels["L1"] = inside(colmap[:, :2], [x0, y0], [x1, y1])
    labels["L2"] = inside(colmap[:, :2], [u0, v0], [u1, v1])
    if rois is not None:
        for k, box in json.loads(rois.read_text()).items():
            bounds = np.asarray(box, dtype=float)
            if (
                k in labels
                or bounds.shape != (2, 3)
                or not np.isfinite(bounds).all()
                or (bounds[0] >= bounds[1]).any()
            ):
                raise ValueError("invalid declared ROI")
            labels[k] = inside(xyz, *bounds)
    return labels


def evaluate(s, a):
    x = a["xyz"]
    nearest = s.compute_closest_points(
        np.ascontiguousarray(x, dtype=np.float32), nthreads=3
    )
    closest = nearest["points"].numpy()
    ids = nearest["primitive_ids"].numpy().astype(np.int64)
    if not np.isfinite(closest).all():
        raise ValueError("invalid closest surface")
    rays = np.ascontiguousarray(
        np.column_stack((a["center"], a["ray"])), dtype=np.float32
    )
    cast = s.cast_rays(rays, nthreads=3)
    hit = cast["t_hit"].numpy().astype(np.float64)
    first_id = cast["primitive_ids"].numpy().astype(np.int64)
    first_id[~np.isfinite(hit)] = -1
    target = ((x[a["track"]] - a["center"]) * a["ray"]).sum(1)
    if (target <= 0).any() or np.isnan(hit).any():
        raise ValueError("unexpected depth")
    return dict(
        distance=np.linalg.norm(x - closest, axis=1),
        near_face=ids,
        signed_hit_m=hit - target,
        first_face=first_id,
    )


def measurements(result, a, mask):
    v = result["distance"][mask]
    lines = result["signed_hit_m"][mask[a["track"]]]
    hit = lines[np.isfinite(lines)]
    n = len(lines)
    return dict(
        points=stats(v),
        within_0p3m=int((v <= 0.3).sum()),
        over_1m=int((v > 1.0).sum()),
        cycles=int(a["cycle"][mask].sum()),
        rays=n,
        misses=n - len(hit),
        first_abs_m=stats(np.abs(hit)),
        first_early_1m=int((hit < -1).sum()),
        first_late_1m=int((hit > 1).sum()),
        first_good_0p3m=int((np.abs(hit) <= 0.3).sum()),
    )


def candidate(manifest):
    import building_instances as bi

    v, f, e, m = bi.load_mesh_entry(manifest, "A")
    if e.get("file_sha256") and digest(Path(e["path"])) != e["file_sha256"]:
        raise ValueError("mesh changed")
    return scene(v, f), m, e["digest"]


def run(tracks, coverage, l1, selection, out, mesh, roi):
    a, meta = load_tracks(tracks)
    if meta["meta"]["selection"] != digest(selection):
        raise ValueError("unknown selection")
    out.mkdir(parents=True, exist_ok=False)
    stat = dict(
        landmarks=digest(tracks / "landmarks.json"),
        coverage=digest(coverage / "coverage_masks.npz"),
        l1=digest(l1),
        selection=digest(selection),
        code=digest(Path(__file__)),
        split=meta["meta"]["split"],
        roi=digest(roi) if roi else None,
        caution="Sparse held-out correspondences with shared registration; no fitting. First-hit errors conditional on a hit.",
    )
    metrics = {}
    labels = None
    for key, path in mesh:
        if not key.isidentifier() or key in metrics or key == "regions":
            raise ValueError("unknown candidate id")
        p = Path(path)
        rt, mat, h = candidate(p)
        if labels is None:
            labels = regions(a["xyz"], mat, coverage, l1, selection, roi)
            stat["matrix"] = mat.tolist()
            np.savez_compressed(out / "regions.npz", **labels)
            stat["regions"] = digest(out / "regions.npz")
        elif not np.array_equal(mat, stat["matrix"]):
            raise ValueError("inconsistent reference frame")
        score = evaluate(rt, a)
        del rt
        archive = out / f"{key}.npz"
        np.savez_compressed(archive, **score)
        metrics[key] = dict(
            mesh_hash=h,
            manifest_hash=digest(p),
            sha256=digest(archive),
            regions={k: measurements(score, a, t) for k, t in labels.items()},
        )
        for k in ("E", "C", "outside", "L1", "L2"):
            row = metrics[key]["regions"][k]
            print(
                key,
                k,
                row["points"]["n"],
                *[round(row["points"].get(q, -1), 4) for q in ("p50", "p95")],
                row["rays"],
                row["misses"],
                row["first_good_0p3m"],
                flush=True,
            )
    (out / "check.json").write_text(
        json.dumps(dict(meta=stat, candidates=metrics), indent=2, allow_nan=False)
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["tracks", "coverage", "l1", "selection", "out"]:
        p.add_argument(name, type=Path)
    p.add_argument("--roi", type=Path)
    p.add_argument("--mesh", action="append", nargs=2, required=True)
    run(**vars(p.parse_args()))
