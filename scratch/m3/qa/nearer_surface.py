"""Check how often nearer measured depths are explained by nearer mesh hits.

Cast only the original preselected training view rays, never a relabeling or a
depth computation. All original sample locations and valid-depth totals must
balance against coarse_trace. Reuse its one-metre diagnostic tolerance.
"""

import argparse
from pathlib import Path
import numpy as np

from scratch.m3.qa import coarse_trace as ct
from scratch.m3.qa import zone_summary as zs
from scratch.m3.train_workspace import digest
from scratch.m3.rf.solve import load_json, publish


def classify(depth_delta, front_delta, epsilon):
    if (
        depth_delta.shape != front_delta.shape
        or np.any(~np.isfinite(depth_delta))
        or np.any(np.isnan(front_delta))
        or np.any(np.isneginf(front_delta))
        or epsilon <= 0
        or not np.isfinite(epsilon)
    ):
        raise ValueError("invalid distance pairs")
    nearer = depth_delta < -epsilon
    early = front_delta < -epsilon
    coincide = np.abs(depth_delta - front_delta) <= epsilon
    target = np.abs(depth_delta) <= epsilon
    return np.column_stack(
        [
            nearer,
            nearer & early & coincide,
            nearer & early & ~coincide,
            nearer & ~early & np.isfinite(front_delta),
            nearer & ~np.isfinite(front_delta),
            target,
            target & (np.abs(front_delta) <= epsilon),
            depth_delta > epsilon,
        ]
    )


def cast(rt, camera, pos):
    vectors = pos - camera
    length = np.linalg.norm(vectors, axis=1)
    if np.any(length <= 0):
        raise ValueError("invalid direction")
    rays = np.column_stack(
        (np.broadcast_to(camera, pos.shape), vectors / length[:, None])
    )
    hit = rt.cast_rays(np.ascontiguousarray(rays, np.float32), nthreads=2)
    return hit["t_hit"].numpy() - length, hit["primitive_ids"].numpy()


def tally(x):
    n, a, b, c, d, near, agree, far = x.astype("i8").T
    if np.any(x < 0) or np.any(n != a + b + c + d) or np.any(agree > near):
        raise ValueError("nonexclusive depth buckets")
    m = near + n + far
    eligible = m >= 3
    fg = eligible & (2 * n > m)
    return dict(
        sites=len(x),
        measured_sites=int(eligible.sum()),
        measured=int(m.sum()),
        foreground=int(fg.sum()),
        majority_matched=int((fg & (2 * a > n)).sum()),
        foreground_with_target=int((fg & (near >= 3)).sum()),
        foreground_without_target=int((fg & (near == 0)).sum()),
        nearer=int(n.sum()),
        matches_earlier=int(a.sum()),
        other_earlier=int(b.sum()),
        no_earlier=int(c.sum()),
        no_intersection=int(d.sum()),
        near_target=int(near.sum()),
        matches_target=int(agree.sum()),
        farther=int(far.sum()),
    )


def verify_totals(k, prior):
    before = prior["sight"]
    col = before["by_tolerance"][1]
    if any(k[j] != before[j] for j in ("sites", "measured")) or any(
        k[j] != col[h]
        for j, h in (
            ("measured_sites", "at_least_three_measured"),
            ("foreground", "majority_nearer"),
            ("nearer", "nearer"),
            ("near_target", "near"),
            ("farther", "farther"),
        )
    ):
        raise ValueError("new or missing rays")


def run(root, ws, coverage, inputs, source, out):
    import building_instances as bi

    a = load_json(source / "trace.json")
    manifest = root / "bound/mesh_manifest.json"
    survey = load_json(root / "terrain/survey.json")
    cov = digest(coverage / "coverage_masks.npz")
    cfg = a["config"]
    tol = cfg["range_differences_m"][1]
    if (
        out.exists()
        or tol != 1
        or a["bindings"]["coverage"] != cov
        or survey["coverage"] != cov
        or a["bindings"]["mesh"] != digest(manifest)
        or a["bindings"]["survey"] != digest(root / "terrain/survey.json")
        or survey["binding"]["manifest"] != digest(manifest)
        or a["sha256"] != digest(source / "samples.npz")
    ):
        raise ValueError("diagnostic binding mismatch or output exists")
    names, poses, mat, receipts = ct.dc.frozen(ws, inputs, manifest)
    v, f, meta, actual = bi.load_mesh_entry(manifest, "A")
    if digest(Path(meta["path"])) != survey["binding"]["mesh"] or not np.array_equal(
        actual, mat
    ):
        raise ValueError("mismatched frame or mesh")
    product, g, t, reg, _, _ = zs.verify(root, coverage)
    with np.load(root / "product/faces.npz", allow_pickle=False) as data:
        labels = data["label_id"]
    if len(labels) != len(f):
        raise ValueError("foreign labels")
    take, pts = ct.sample(g, t["top"], reg, cfg["sight_stride"])
    with np.load(source / "samples.npz", allow_pickle=False) as z:
        if not np.array_equal(take, z["take"]):
            raise ValueError("sample locations changed")
        expect = z["ranges"][1]
        inside = z["inside"]
    rt = ct.geometry.scene(v, f)
    counts = np.zeros((len(pts), 8), dtype="u4")
    views = np.zeros(len(pts), dtype="u4")
    by_label = np.zeros((len(pts), 8), "u4")
    for j, name in enumerate(names, 1):
        pose = poses[name]
        uv, ok, z = ct.view_support.project(pts, mat, pose)
        views += ok
        if not ok.any():
            continue
        depth, normal = ct.dc.maps(ws, name, pose, receipts[name])
        indices, delta = ct.ranges(uv, z, ok, pose[2], depth, normal)
        del depth, normal
        if not len(indices):
            continue
        camera = mat[:3, :3] @ (-pose[0].T @ pose[1]) + mat[:3, 3]
        diff, face = cast(rt, camera, pts[indices])
        classes = classify(delta, diff, tol)
        counts[indices] += classes
        valid = classes[:, 1]
        by_label[indices[valid], labels[face[valid]]] += 1
        if j % 100 == 0:
            print(j, flush=True)
    if not np.array_equal(views, inside) or not np.array_equal(
        counts[:, [0, 5, 7]], expect
    ):
        raise ValueError("sight ledger changed")
    if not np.array_equal(by_label.sum(1), counts[:, 1]):
        raise ValueError("unaccounted foreground label")

    def summarize(mask):
        stats = tally(counts[mask])
        stats.update(
            {
                "hit_" + name: int(v)
                for name, v in zip(
                    product["classes"], by_label[mask].sum(0), strict=True
                )
            }
        )
        return stats

    regions = {}
    for name in ("E", "EC", "outside"):
        regions[name] = summarize(np.isin(reg[take], ct.REGIONS[name]))
        verify_totals(regions[name], a["zones"][name])
    locations = np.flatnonzero(take)
    tx, ty = np.floor(ct.terrain_grid.xy_of(locations, g) / cfg["tile_m"]).astype(int).T
    peripheral = np.isin(reg[take], ct.REGIONS["outside"])
    rows = []
    ref = [item["tile"][::-1] for item in a["tiles"]]
    if ref != sorted(ref) or len(set(map(tuple, ref))) != len(ref):
        raise ValueError("repeated or reordered tile")
    for i, r in enumerate(a["tiles"], 1):
        x, y = r["tile"]
        k = summarize(peripheral & (tx == x) & (ty == y))
        verify_totals(k, r)
        rows.append(dict(id=f"P{i:02d}", **k))
    if any(
        sum(p[key] for p in rows) != q for key, q in regions["outside"].items()
    ) or any(
        regions["EC"][key] + regions["outside"][key] != val
        for key, val in regions["E"].items()
    ):
        raise ValueError("inconsistent regional accounting")
    out.mkdir(parents=True)
    np.savez_compressed(out / "samples.npz", counts=counts, by_label=by_label)
    publish(
        out / "summary.json",
        dict(
            code=digest(Path(__file__)),
            trace=digest(source / "trace.json"),
            receipts=digest(ws / "inventory.csv"),
            samples=digest(out / "samples.npz"),
            product=digest(root / "product/manifest.json"),
            n_train=len(names),
            tolerance_m=tol,
            regions=regions,
            rows=rows,
            scope="Training views only. Foreground counts sites with at least 3 measured depths and a strict majority more than 1 m closer than the target. matches_earlier counts those nearer samples where the same ray hits the mesh >1 m early and within 1 m of the measured depth. hit_* counts these matches by the first-hit surface label. Shared data, not a truth label. No surface or class changes.",
        ),
    )
    print("E", regions["E"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "ws", "coverage", "inputs", "source", "out"):
        p.add_argument(key, type=Path)
    run(**vars(p.parse_args()))
