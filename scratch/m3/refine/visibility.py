"""Separate missed geometry, unlabelled rays, weak votes and explicit contradictions.

No changes to the release. Measure the existing train-only DINOv3 probe on
top surfaces with at least three independent first-hit frames. Reserve
additional image and local geometry checks for a separate experiment.
"""

import argparse
from pathlib import Path

import numpy as np
from scratch.m3.qa.surface_audit import region_codes, REGIONS
from scratch.m3.refine import patch_probe, patch_vote, terrain_grid
from scratch.m3.refine.geometry import grid_data
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest
from scratch.m4.holdout import load_scene


NAMES = [
    "known",
    "no_hit",
    "unlabelled_1_2",
    "unlabelled_3_plus",
    "no_valid_vote",
    "insufficient_vote",
    "roof_conflict",
    "height_conflict",
    "no_surface",
]


def classify(lab, raw, method, seen, with_label, valid):
    if (
        np.any(seen < with_label)
        or np.any(with_label < valid)
        or np.any((lab == 0) & (raw > 0) & ~np.isin(method, [2, 6]))
    ):
        raise ValueError("invalid ray counts or missing provenance")
    state = np.select(
        [
            lab != 0,
            method == 2,
            method == 6,
            seen == 0,
            (with_label == 0) & (seen < 3),
            with_label == 0,
            valid == 0,
        ],
        [0, 6, 7, 1, 2, 3, 4],
        default=5,
    ).astype(np.uint8)
    if not np.array_equal(state > 0, lab == 0):
        raise ValueError("known label leaked into unknown pool")
    return state


def summarize(zone, state, weight=None):
    if (
        zone.shape != state.shape
        or zone.ndim != 1
        or np.any(zone > 7)
        or np.any(zone < 0)
        or np.any(state < 0)
        or np.any(state >= len(NAMES))
    ):
        raise ValueError("wrong coverage domain")
    a = np.bincount(
        zone.astype(int) * len(NAMES) + state, weights=weight, minlength=8 * len(NAMES)
    ).reshape(8, -1)
    rows = {}
    for k, ids in REGIONS.items():
        hist = a[ids].sum(0)
        rows[k] = dict(zip(NAMES, hist.tolist()))
        rows[k].update(unknown=hist[1:-1].sum().item(), total=hist.sum().item())
    return rows


def first_hits(root, b, directory):
    source = root / "semantic/vote/A_04_mesh_attributes.npz"
    dest = directory / "A_04_mesh_attributes.npz"
    with np.load(dest) as measured:
        if dest.resolve() != source.resolve():
            with np.load(source) as old:
                if not set(old.files) <= set(measured.files):
                    raise ValueError("missing vote fields")
                for k in old.files:
                    if not np.array_equal(old[k], measured[k]):
                        raise ValueError("replay mismatch " + k)
        g = measured["geometry_view_count"]
        n = int(measured["matched_view_count"].item())
    index = load_json(root / "semantic/verified_seg/index.json")
    if (
        g.shape != (len(b.f),)
        or g.dtype != np.uint16
        or np.max(g) > n
        or n != len(index["receipts"])
    ):
        raise ValueError("frame count mismatch")
    return g, digest(dest)


def account(b, g, t, zones, state):
    area = np.empty(len(b.f), float)
    zone = np.zeros(len(b.f), "u1")
    for i in range(0, len(b.f), 160000):
        sl = slice(i, i + 160000)
        tri = b.v[b.f[sl]].astype(float)
        area[sl] = (
            np.linalg.norm(
                np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
            )
            * 0.5
        )
        y, x, ok = terrain_grid.locations(tri.mean(1)[:, :2], g)
        zone[sl] = np.where(ok, zones[y, x], 0)
    flat = t["face"].ravel()
    hit = flat >= 0
    visible = np.zeros(len(b.f), bool)
    visible[flat[hit]] = True
    sky = np.full(len(flat), 8, "u1")
    sky[hit] = state[flat[hit]]
    result = dict(
        faces=summarize(zone, state),
        surface_m2=summarize(zone, state, area),
        sky_m2=summarize(zones.ravel(), sky, np.full(len(flat), g["step"] ** 2)),
    )
    return result, visible, zone


def scores(root, b, selection, cache, options, ids):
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
        raise ValueError("wrong probe binding")
    with np.load(data) as fit:
        return patch_vote.measure(
            b, ids, cams, cache, key, opts, receipts, probe, fit, load_json(options)
        )


def run(root, coverage, vote, selection, cache, options, out):
    b, variants = load_scene(root)
    meta = load_json(root / "product/manifest.json")
    if meta["coverage"] != digest(coverage / "coverage_masks.npz"):
        raise ValueError("outdated region mask")
    measured, sha = first_hits(root, b, vote)
    with np.load(root / "product/faces.npz") as data:
        state = classify(
            variants["product"][0],
            variants["raw"][0],
            data["method"],
            measured,
            b.data["visible_view_count"],
            b.data["valid_view_count"],
        )
    g, t = terrain_grid.load_survey(root / "terrain", b)
    zones = region_codes(*grid_data(coverage), g)
    result, sky, zone = account(b, g, t, zones, state)
    for k, m in result.items():
        past = (
            meta["surface_m2"]["final"]
            if k == "surface_m2"
            else meta["counts" if k == "faces" else k]
        )
        for reg, row in m.items():
            if not np.allclose(
                [row["unknown"], row["no_surface"], row["total"]],
                [past[reg][key] for key in ["unknown", "missing", "total"]],
                rtol=1.0e-9,
                atol=1.0e-5,
            ):
                raise ValueError("denominator drift " + k + reg)
    ids = np.flatnonzero(sky & (state > 0) & (measured >= 3) & ((zone & 3) > 0))
    print("visible unknown candidates", len(ids), result["sky_m2"]["C"], flush=True)
    stats = scores(root, b, selection, cache, options, ids)
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        out / "scores.npz",
        face=ids,
        state=state[ids],
        geometry_views=measured[ids],
        **stats,
    )
    publish(
        out / "visibility.json",
        dict(
            code=digest(Path(__file__)),
            binding=b.binding,
            product=digest(root / "product/manifest.json"),
            mask=meta["coverage"],
            first_hits=sha,
            probe=digest(root / "probe/probe.json"),
            sampler=digest(Path(patch_vote.__file__)),
            output=digest(out / "scores.npz"),
            options=load_json(options),
            selection=digest(selection),
            scores=len(ids),
            names=NAMES,
            **result,
            note="Surface area uses triangle centroids. Sky is a first-hit projection. Unknown-score analysis only, no relabelling.",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ["root", "coverage", "vote", "selection", "cache", "options", "out"]:
        p.add_argument(arg, type=Path)
    run(**vars(p.parse_args()))
