"""Prepare a screen-only mesh. All vehicle triangles stay at their original positions.

The ID of a triangle in this file is local to the preview. Keep a separate
source correspondence and report projected disagreement with the source.
No new values are written into the measured product or any RT scene.
"""

import argparse
from pathlib import Path
import numpy as np
from scratch.m3.qa import instance_scene as io


def collapse(v, f, q, step, fixed=None):
    if not 0 < step < np.inf:
        raise ValueError("invalid cell size")
    mobile = q["label_id"] == 7
    protected = np.zeros(len(v), bool)
    if fixed is not None:
        if fixed.dtype != bool or fixed.shape != protected.shape:
            raise ValueError("invalid fixed vertex selection")
        protected |= fixed
    protected[f[mobile]] = True
    # Retain at least one complete triangle per class and per instance.
    _, first = np.unique(io.grouping(q), return_index=True)
    protected[f[first]] = True
    cells = np.floor(v / step).astype("i8")
    cells -= cells.min(0)
    if cells.max() >= 1 << 20:
        raise ValueError("preview extent")
    group = cells[:, 0] + (cells[:, 1] << 20) + (cells[:, 2] << 40)
    group[protected] = -1 - np.arange(protected.sum())
    _, idx, counts = np.unique(group, return_inverse=True, return_counts=True)
    idx = idx.ravel()
    del group, cells
    verts = np.column_stack([np.bincount(idx, weights=c) / counts for c in v.T]).astype(
        "f"
    )
    tmp = idx[f].astype("i4")
    ids = np.flatnonzero(
        (tmp[:, 0] != tmp[:, 1]) & (tmp[:, 1] != tmp[:, 2]) & (tmp[:, 0] != tmp[:, 2])
    )
    face = tmp[ids]
    tri = verts[face].astype(float)
    a = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    if np.any(mobile[ids] & (a <= 0)):
        raise ValueError("degenerate source vehicle")
    mask = a > 0
    # Multiple fine triangles can collapse to the same coarse one.
    ids = ids[mask]
    key = np.sort(tmp[ids], axis=1)
    unique = np.unique(key.view("V12").ravel(), return_index=True)[1]
    ids = np.sort(ids[unique])
    vid, inv = np.unique(tmp[ids].ravel(), return_inverse=True)
    verts = verts[vid]
    faces = inv.reshape(-1, 3).astype("i4")
    attr = {k: data[ids] for k, data in q.items()}
    if not np.array_equal(
        verts[faces[mobile[ids]]], v[f[mobile]]
    ) or not np.array_equal(np.unique(io.grouping(attr)), np.unique(io.grouping(q))):
        raise ValueError("preview lost an object or altered a vehicle")
    return verts, faces, attr, ids


def run(root, view, out, step):
    from scratch.m3.qa.class_views import orthographic
    from scratch.m3.refine import geometry
    from scratch.m3.rf.solve import publish

    opts = io.options()
    v, f, q, manifest = io.load_product(root)
    v = np.array(v, dtype="f", order="C", copy=True)
    verts, faces, attr, ids = collapse(v, f, q, step)
    out.mkdir(exist_ok=False, parents=True)
    np.savez_compressed(out / "lod.npz", v=verts, f=faces, source=ids, **attr)
    frame = opts["frames"][view][0]
    a = orthographic(geometry.scene(v, f), frame)
    b = orthographic(geometry.scene(verts, faces), frame)
    original = np.where(a < 0, 8, q["label_id"][a])
    approx = np.where(b < 0, 8, attr["label_id"][b])
    visible = (a >= 0) | (b >= 0)
    if not visible.any():
        raise ValueError("empty view")
    meta = dict(
        view=view,
        step_m=step,
        source=manifest,
        triangles=len(faces),
        original=len(f),
        code=io.sha(Path(__file__)),
        sha=io.sha(out / "lod.npz"),
        frame=frame,
        original_visible_pixels=int((a >= 0).sum()),
        changed_pixels=int((approx != original).sum()),
        exact_label_agreement=float((original[visible] == approx[visible]).mean()),
        vehicle_faces_unchanged=int((q["label_id"] == 7).sum()),
        note="Preview only. Geometry is simplified and evidence is inherited. Use the source for measurement.",
    )
    publish(out / "lod.json", meta)
    print(view, len(f), len(faces), meta["exact_label_agreement"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("view", choices=["L1", "L2"])
    p.add_argument("out", type=Path)
    p.add_argument("--step", type=float, required=True)
    run(**vars(p.parse_args()))
