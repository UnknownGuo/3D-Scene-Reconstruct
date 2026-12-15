"""Reversible, review-only subset of original faces, not a reconstruction stage.

An entire face is excluded only when its bounding ball is more than four
fine cells away from every retained point. A single distant sample is
insufficient. Keep original IDs, and test actual rays after exclusion.
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from scratch.m3.qa import instance_scene as io
from scratch.m3.qa import landmark_check as lc
from scratch.m3.qa import paired_geometry as pg
from scratch.m3.qa import surface_support as ss
from scratch.m3.qa import zone_summary as zs
from scratch.m3.qa.surface_audit import REGIONS
from scratch.m3.refine import geometry, terrain_grid
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest

ZONES = ("E", "EC", "outside", "semantic")


def native_vertices(v):
    # A binary PLY header may end on an unaligned byte. Open3D only accepts
    # native buffer 'f', not the unaligned '=f' exposed by this memmap.
    return np.require(v, dtype=np.float32, requirements=["C", "A", "W", "O"])


def clearance(xyz, vertices, faces):
    """Return a lower bound on the distance of every point of a triangle.

    Every point on a triangle lies no farther from its centroid than its
    farthest vertex. Subtract this radius from the exact nearest point distance.
    """
    if (
        xyz.ndim != 2
        or xyz.shape[1] != 3
        or not len(xyz)
        or not np.isfinite(xyz).all()
        or vertices.ndim != 2
        or vertices.shape[1] != 3
        or not np.isfinite(vertices).all()
        or faces.ndim != 2
        or faces.shape[1] != 3
        or faces.dtype.kind not in "iu"
        or not len(faces)
        or faces.min() < 0
        or faces.max() >= len(vertices)
    ):
        raise ValueError("invalid candidate surface")
    tree = cKDTree(xyz, leafsize=32, balanced_tree=False)
    bound = np.empty(len(faces), np.float64)
    for offset in range(0, len(faces), 125000):
        sl = slice(offset, offset + 125000)
        p = vertices[faces[sl]].astype(np.float64)
        c = p.mean(axis=1)
        radius = np.linalg.norm(p - c[:, None, :], axis=2).max(axis=1)
        d = tree.query(c, workers=2)[0]
        bound[sl] = np.maximum(0.0, d - radius)
    if not np.isfinite(bound).all():
        raise ValueError("nonfinite nearest distance")
    return bound


def select(lower, step):
    if (
        lower.ndim != 1
        or not len(lower)
        or not np.isfinite(lower).all()
        or lower.min() < 0
        or not np.isfinite(step)
        or step <= 0
    ):
        raise ValueError("invalid support bound")
    keep = lower <= 4 * step + 1e-6
    if not keep.any():
        raise ValueError("no supported face")
    return keep


def ownership(q, keep):
    if (
        keep.dtype != bool
        or keep.ndim != 1
        or any(v.shape != keep.shape for v in q.values())
    ):
        raise ValueError("face map mismatch")
    result = {}
    for name in ("building_instance_id", "vehicle_candidate_id"):
        tag = q[name]
        if tag.dtype.kind not in "iu" or tag.min() < 0:
            raise ValueError("invalid ownership id")
        affected = np.unique(tag[(~keep) & (tag > 0)])
        result[name] = dict(
            removed_faces=int(np.count_nonzero((~keep) & (tag > 0))),
            touched=int(len(affected)),
            lost=int(len(np.setdiff1d(affected, tag[keep]))),
        )
    return result


def recast(scene, grid, base, keep, parents, ceiling):
    """Only first hits on removed faces need another cast; empty rays stay empty."""
    faces = base["face"]
    top = base["top"]
    if (
        not np.array_equal(np.flatnonzero(keep), parents)
        or faces.min() < -1
        or faces.max() >= len(keep)
        or not np.array_equal(faces >= 0, np.isfinite(top))
    ):
        raise ValueError("invalid source first hits")
    ids = np.flatnonzero((faces >= 0) & ~keep[faces.clip(min=0)])
    new = faces.copy()
    for i in range(0, len(ids), 120000):
        k = ids[i : i + 120000]
        f, z = geometry.topdown(scene, terrain_grid.xy_of(k, grid), ceiling)
        good = f >= 0
        if np.any(z[good] > top.ravel()[k[good]] + 0.005):
            raise ValueError("new occluding surface")
        new.ravel()[k] = np.where(good, parents[f.clip(min=0)], -1)
    if np.any(~keep[new[new >= 0]]) or np.any((new >= 0) & (faces < 0)):
        raise ValueError("unexpected surface after removal")
    return new


def validation(root, folder, scene, src, keep):
    checked = root.parent / "validation"
    meta = load_json(checked / "check.json")
    z = meta["meta"]
    if (
        z["split"] != "val"
        or z["landmarks"] != digest(folder / "landmarks.json")
        or z["regions"] != digest(checked / "regions.npz")
        or z["code"] != digest(Path(lc.__file__))
        or meta["candidates"]["train"]["manifest_hash"] != src["mesh"]
    ):
        raise ValueError("require the original training mesh and validation tracks")
    data, meta_t = lc.load_tracks(folder)
    if meta_t["meta"]["split"] != "val":
        raise ValueError("lock the test split")
    with np.load(checked / "regions.npz") as raw:
        masks = {k: raw[k] for k in ("E", "EC", "outside")}
    base = pg.bound(checked, meta, "train", data, masks)
    after = lc.evaluate(scene, data)
    result = {}
    for k, m in masks.items():
        cut = m[data["track"]]
        old = base["first_face"]
        selected = (old >= 0) & ~keep[old.clip(min=0)] & cut
        result[k] = dict(
            paired=pg.paired(base, after, data["track"], m),
            changed_first_faces=int(selected.sum()),
            summary=lc.measurements(after, data, m),
        )
    return result


def run(root, coverage, trace, tracks, out):
    if out.exists():
        raise FileExistsError(out)
    g, m, top, kept, points, mat, log, src = ss.read(root, coverage, trace)
    info, g2, survey, reg, _, _ = zs.verify(root, coverage)
    v, f, q, manifest = io.load_product(root)
    if (
        g != g2
        or not np.array_equal(top, survey["top"], equal_nan=True)
        or info["binding"]["manifest"] != src["mesh"]
    ):
        raise ValueError("different source mesh")
    print("geometry and input hashes verified", flush=True)
    lower = clearance(ss.transform(points, mat), v, f)
    step = g["step"]
    keep = select(lower, step)
    owners = ownership(q, keep)
    parent = np.flatnonzero(keep)
    print("kept", len(parent), "of", len(f), owners, flush=True)
    scene = geometry.scene(native_vertices(v), f[keep])
    report = validation(root, tracks, scene, src, keep)
    faces = recast(scene, g, survey, keep, parent, float(v[:, 2].max() + 50.0))
    lab, ev = zs.raster(faces, q["label_id"], q["evidence_type"])
    zones = {}
    for k in ZONES:
        inside = np.isin(reg, REGIONS[k])
        z = zs.count(lab[inside], ev[inside], step**2)
        base = survey["face"]
        changed = (faces != base) & inside
        old = info["sky_m2"][k]
        gaps = changed & (faces < 0)
        if (
            not np.array_equal(m[k], inside)
            or old["missing"] != log["zones"][k]["missing"] * step**2
            or z["missing"] != old["missing"] + int(gaps.sum()) * step**2
        ):
            raise ValueError("region or gap drift")
        zones[k] = dict(
            after_m2=z,
            added_gap_m2=int(gaps.sum()) * step**2,
            exposed_underneath_m2=int((changed & ~gaps).sum()) * step**2,
            removed_top_by_label_m2=(
                np.bincount(q["label_id"][base[changed]], minlength=8) * step**2
            ).tolist(),
        )
    out.mkdir(parents=True)
    saved = out / "subset.npz"
    np.savez_compressed(saved, keep=keep, first_face=faces)
    with np.load(saved, allow_pickle=False) as file:
        if not np.array_equal(file["keep"], keep) or not np.array_equal(
            file["first_face"], faces
        ):
            raise ValueError("bad saved subset")
    stat = dict(
        bindings=src,
        product=manifest,
        sha256=digest(saved),
        code=digest(Path(__file__)),
        trace=digest(trace / "trace.json"),
        validation_source=digest(root.parent / "validation/check.json"),
        limit_m=4 * step,
        faces=len(f),
        keep=int(keep.sum()),
        removed=int((~keep).sum()),
        by_label=np.bincount(q["label_id"][~keep], minlength=8).tolist(),
        by_evidence=np.bincount(q["evidence_type"][~keep], minlength=3).tolist(),
        owners=owners,
        zones=zones,
        validation=report,
        note="Review only. A face is hidden if the closest point to its centroid is farther away than 4 cell widths plus its centroid radius. This one-sided test cannot catch all bridging. Unmodified face geometry, labels and source IDs. No filling. Regions in square metres, check rays on validation only.",
    )
    publish(out / "report.json", stat)
    print(
        "removed", stat["removed"], "added gaps", zones["E"]["added_gap_m2"], flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "coverage", "trace", "tracks", "out"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
