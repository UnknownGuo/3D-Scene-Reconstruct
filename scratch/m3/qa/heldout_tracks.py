"""Triangulate consistent, distinct-camera landmarks without using a candidate mesh."""

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from scratch.m3.qa.heldout_pairs import metadata, project
from scratch.m3.refine.geometry import stats
from scratch.m3.train_workspace import digest


def edges(folder, views, paired):
    data = json.loads((paired / "pairs.json").read_text())
    cfg = paired / "binding.json"
    if data["meta"] != json.loads(cfg.read_text()) or data["meta"]["views"] != digest(
        folder / "views.json"
    ):
        raise ValueError("unbound matches")
    queue = data["meta"]["pairs"]
    chunks = []
    offset = 0
    for block in data["blocks"]:
        source = paired / block["file"]
        if (
            digest(source) != block["sha256"]
            or block["binding"] != digest(cfg)
            or block["start"] != offset
        ):
            raise ValueError("changed pair block")
        with np.load(source) as z:
            a = z["edges"]
        if (
            a.shape != (block["verified"], 4)
            or not np.issubdtype(a.dtype, np.integer)
            or np.any(a < 0)
            or not set(map(tuple, np.unique(a[:, :2], axis=0))).issubset(
                map(tuple, queue[offset : offset + 30])
            )
        ):
            raise ValueError("invalid pair data")
        offset += min(30, len(queue) - offset)
        chunks.append(a)
    if offset != len(queue) or not chunks:
        raise ValueError("incomplete pair blocks")
    a = np.vstack(chunks)
    for side in (0, 1):
        for gi in np.unique(a[:, side]):
            if a[a[:, side] == gi, side + 2].max() >= len(views[gi]["uv"]):
                raise ValueError("invalid keypoint")
    return a


def components(a):
    """Do not arbitrarily split conflicting tracks with duplicate camera IDs."""
    if (
        len(a) == 0
        or a.ndim != 2
        or a.shape[1] != 4
        or np.any(a[:, 0] >= a[:, 1])
        or np.any(a < 0)
    ):
        raise ValueError("invalid matches")
    if len(np.unique(a, axis=0)) != len(a):
        raise ValueError("duplicate matches")
    nodes, inv = np.unique(
        a[:, [0, 2, 1, 3]].reshape(-1, 2), axis=0, return_inverse=True
    )
    u, w = inv.reshape(-1, 2).T
    n = len(nodes)
    graph = coo_matrix((np.ones(len(u), bool), (u, w)), shape=(n, n)).tocsr()
    count, idx = connected_components(graph, directed=False)
    size = np.bincount(idx, minlength=count)
    graph_edges = np.bincount(idx[u], minlength=count)
    order = np.lexsort((nodes[:, 0], idx))
    prev, following = order[:-1], order[1:]
    same = (idx[prev] == idx[following]) & (nodes[prev, 0] == nodes[following, 0])
    unique = np.ones(count, bool)
    unique[idx[prev[same]]] = False
    take = unique & (size >= 3)
    labels = np.cumsum(take) - 1
    good = order[take[idx[order]]]
    return (
        nodes[good],
        labels[idx[good]],
        graph_edges[take],
        dict(
            matches=len(a),
            components=count,
            two_camera=int((size == 2).sum()),
            conflicting=int((~unique).sum()),
            eligible=int(take.sum()),
        ),
    )


def triangulate(views, nodes, group, max_error, rms_limit):
    n = len(nodes)
    if n == 0 or max_error <= 0 or rms_limit <= 0:
        raise ValueError("no tracks or invalid limits")
    m = group.max() + 1
    c = np.empty((n, 3))
    ray = np.empty((n, 3))
    uv = np.empty((n, 2))
    focal = np.empty(n)
    by_view = {}
    for gi in np.unique(nodes[:, 0]):
        rows = np.flatnonzero(nodes[:, 0] == gi)
        by_view[gi] = rows
        view = views[gi]
        j = nodes[rows, 1]
        c[rows] = view["center"]
        ray[rows] = view["ray"][j]
        uv[rows] = view["uv"][j]
        focal[rows] = np.diag(view["K"])[:2].mean()
    Q = np.eye(3) - ray[:, :, None] * ray[:, None, :]
    right = (Q @ c[..., None])[..., 0]
    w = np.ones(n)
    for _ in range(2):
        mat = np.zeros((m, 3, 3))
        rhs = np.zeros((m, 3))
        np.add.at(mat, group, Q * w[:, None, None])
        np.add.at(rhs, group, right * w[:, None])
        eig = np.linalg.eigvalsh(mat)
        stable = eig[:, 0] > 1e-6 * eig[:, 2]
        xyz = np.zeros_like(rhs)
        xyz[stable] = np.linalg.solve(mat[stable], rhs[stable, :, None])[:, :, 0]
        dist = np.linalg.norm(xyz[group] - c, axis=1)
        w = (focal / np.maximum(dist, 0.1)) ** 2
    error = np.full(n, np.inf)
    for gi, rows in by_view.items():
        p, d = project(xyz[group[rows]], views[gi])
        error[rows] = np.where(d > 0, np.linalg.norm(p - uv[rows], axis=1), np.inf)
    largest = np.zeros(m)
    np.maximum.at(largest, group, error)
    size = np.bincount(group)
    rms = np.sqrt(np.bincount(group, weights=error**2) / size)
    selected = (
        stable & (largest <= max_error) & (rms <= rms_limit) & np.isfinite(xyz).all(1)
    )
    use = selected[group]
    # Linearised sensitivity to one-pixel perturbations, NOT an absolute error bar.
    return dict(
        xyz=xyz[selected],
        rms_px=rms[selected],
        max_px=largest[selected],
        weakest_axis_m_per_px=1 / np.sqrt(eig[selected, 0]),
        n_views=size[selected],
        track=(np.cumsum(selected) - 1)[group[use]],
        gi=nodes[use, 0],
        feature=nodes[use, 1],
        uv=uv[use],
        ray=ray[use],
        error_px=error[use],
        center=c[use],
    ), selected


def run(folder, paired, out, max_error, rms_limit):
    meta, views = metadata(folder)
    a = edges(folder, views, paired)
    nodes, grp, cycles, detail = components(a)
    result, passed = triangulate(views, nodes, grp, max_error, rms_limit)
    if not len(result["xyz"]):
        raise ValueError("no consistent 3+ view tracks")
    result["cycle"] = cycles[passed] >= result["n_views"]
    out.mkdir(parents=True, exist_ok=False)
    archive = out / "landmarks.npz"
    np.savez_compressed(archive, **result)
    summary = dict(
        meta=meta,
        pairs=digest(paired / "pairs.json"),
        code=digest(Path(__file__)),
        criteria=dict(max_px=max_error, rms_px=rms_limit, min_cameras=3),
        matches=detail,
        retained=len(result["xyz"]),
        cycle=int(result["cycle"].sum()),
        cameras=np.unique(result["gi"]).size,
        sha256=digest(archive),
        stats={
            k: stats(result[k])
            for k in ("n_views", "rms_px", "max_px", "weakest_axis_m_per_px")
        },
        caveat="Only shared poses and intrinsics. Sparse textured points, not survey accuracy.",
    )
    (out / "landmarks.json").write_text(
        json.dumps(summary, allow_nan=False, indent=2) + "\n"
    )
    print(
        meta["split"],
        summary["matches"],
        "retained",
        summary["retained"],
        "cycles",
        summary["cycle"],
        "cameras",
        summary["cameras"],
        "rms",
        summary["stats"]["rms_px"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["folder", "paired", "out"]:
        p.add_argument(name, type=Path)
    p.add_argument("--max-error", type=float, default=4.0)
    p.add_argument("--rms-limit", type=float, default=2.5)
    run(**vars(p.parse_args()))
