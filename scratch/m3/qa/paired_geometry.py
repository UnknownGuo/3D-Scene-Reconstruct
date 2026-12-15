"""Reconcile a pair of validation geometries at the same landmark and ray IDs.

The 30 cm band is the existing diagnostic in landmark_check, never a
pass criterion. Only shared hits enter the paired first-hit distributions.
"""

import argparse
from pathlib import Path
import numpy as np

from scratch.m3.qa import landmark_check as lc
from scratch.m3.refine.geometry import stats
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest


def change(a, b):
    if (
        a.ndim != 1
        or a.shape != b.shape
        or any(np.isnan(z).any() or np.isneginf(z).any() for z in (a, b))
    ):
        raise ValueError("invalid paired measurement")

    def state(z):
        return np.where(np.isfinite(z), (np.abs(z) > 0.3).astype(int), 2)

    ia, ib = state(a), state(b)
    matrix = np.bincount(ia * 3 + ib, minlength=9).reshape(3, 3)
    both = (ia < 2) & (ib < 2)
    aa, bb = np.abs(a[both]), np.abs(b[both])
    return dict(
        total=len(a),
        transitions=matrix.tolist(),
        lost=int(matrix[0, 1:].sum()),
        gained=int(matrix[1:, 0].sum()),
        common=int(both.sum()),
        old_on_common=stats(aa),
        new_on_common=stats(bb),
        paired_delta=stats(bb - aa),
    )


def paired(a, b, idx, take):
    x = idx
    if (
        take.dtype.kind != "b"
        or take.ndim != 1
        or idx.ndim != 1
        or idx.dtype.kind not in "iu"
        or (idx < 0).any()
        or (idx >= len(take)).any()
    ):
        raise ValueError("unknown sample index")
    for obj in [a, b]:
        d = obj["distance"]
        z = obj["signed_hit_m"]
        if (
            d.shape != take.shape
            or not np.isfinite(d).all()
            or (d < 0).any()
            or z.shape != idx.shape
            or obj["first_face"].shape != z.shape
            or not np.array_equal(np.isfinite(z), obj["first_face"] >= 0)
        ):
            raise ValueError("invalid point or ray")
    rays = take[x]
    return dict(
        points=change(a["distance"][take], b["distance"][take]),
        rays=change(a["signed_hit_m"][rays], b["signed_hit_m"][rays]),
    )


def bound(folder, info, tag, tracks, regions):
    if not tag.isidentifier() or tag == "regions":
        raise ValueError("bad candidate key")
    record = info["candidates"][tag]
    p = folder / (tag + ".npz")
    if digest(p) != record["sha256"]:
        raise ValueError("unbound measurements")
    with np.load(p, allow_pickle=False) as z:
        a = dict(z)
    for k, t in regions.items():
        if lc.measurements(a, tracks, t) != record["regions"][k]:
            raise ValueError("different membership or statistics")
    return a


def run(tracks, folder, before, after, out):
    if out.exists():
        raise FileExistsError(out)
    meta = load_json(folder / "check.json")
    m = meta["meta"]
    if (
        m["split"] != "val"
        or m["landmarks"] != digest(tracks / "landmarks.json")
        or m["regions"] != digest(folder / "regions.npz")
        or m["code"] != digest(Path(lc.__file__))
        or before == after
    ):
        raise ValueError("require different candidates from one validation check")
    a, t = lc.load_tracks(tracks)
    if t["meta"]["split"] != "val":
        raise ValueError("non-validation observations")
    with np.load(folder / "regions.npz", allow_pickle=False) as z:
        masks = {k: z[k] for k in ("E", "EC", "outside", "C", "L1", "L2")}
    if np.any(masks["EC"] & masks["outside"]) or not np.array_equal(
        masks["E"], masks["EC"] | masks["outside"]
    ):
        raise ValueError("regions overlap or incomplete")
    x = bound(folder, meta, before, a, masks)
    y = bound(folder, meta, after, a, masks)
    result = {}
    for key, mask in masks.items():
        q = paired(x, y, a["track"], mask)
        first = meta["candidates"][before]["regions"][key]
        second = meta["candidates"][after]["regions"][key]
        for part, metric in (("points", "within_0p3m"), ("rays", "first_good_0p3m")):
            if q[part]["gained"] - q[part]["lost"] != second[metric] - first[metric]:
                raise ValueError("unreconciled transitions")
        result[key] = q
    for part in ["points", "rays"]:
        e, c, b = [
            np.array(result[k][part]["transitions"]) for k in ["E", "EC", "outside"]
        ]
        if not np.array_equal(e, c + b):
            raise ValueError("different area accounting")
    publish(
        out,
        dict(
            code=digest(Path(__file__)),
            source=digest(folder / "check.json"),
            before=before,
            after=after,
            states=["at most 0.3 m", "more than 0.3 m", "no hit"],
            regions=result,
            note="Rows before and columns after. Absolute errors paired only on common hits. All rays in transitions. Multiple views of one point are correlated.",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tracks", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("before")
    p.add_argument("after")
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
