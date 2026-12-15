"""Separate multi-view canopy support from pavement labels at elevated surfaces.

Produces a derived semantic proposal and footprint, never moves vertices or
marks inferred crowns as direct observations. Unknown faces stay unknown.
"""

import argparse
import json
from pathlib import Path
import numpy as np
from scipy import ndimage as nd
from scratch.m3.qa.scene_bundle import read
from scratch.m3.refine.terrain_grid import load_survey, locations
from scratch.m3.train_workspace import digest


def green(rgb):
    rgb = rgb.astype(np.float32, copy=False)
    return rgb[..., 1] - (rgb[..., 0] + rgb[..., 2]) * 0.5


def evidence(label, woody, building, valid, excess, opts):
    denom = np.maximum(valid, 1)
    return (
        np.isin(label, [2, 3, 4, 5])
        & (woody >= opts["min_woody_views"])
        & (woody / denom >= opts["min_fraction"])
        & (building / denom <= opts["max_building_fraction"])
        & ((excess >= opts["excess_green"]) | ((label == 3) & (woody / denom >= 0.5)))
    )


def coherent(grid, top, height, seeds, allowed, opts):
    step = grid["step"]
    radius = opts["neighbor_m"] / step
    if radius < 1 or opts["min_crown_m2"] <= 0 or opts["min_seeds"] < 1:
        raise ValueError("invalid crown settings")
    n = int(np.ceil(radius))
    y, x = np.ogrid[-n : n + 1, -n : n + 1]
    foot = x * x + y * y <= radius**2
    support = nd.convolve(
        seeds.astype(np.int32), foot.astype(np.int32), mode="constant"
    )
    region = (
        allowed
        & (height >= opts["min_top_m"])
        & (height <= opts["max_top_m"])
        & np.isfinite(top)
        & (support >= opts["min_seeds"])
    )
    obj, count = nd.label(region)
    sizes = np.bincount(obj[seeds & region], minlength=count + 1)
    keep = sizes * step**2 >= opts["min_crown_m2"]
    keep[0] = False
    return keep[obj], support


def channels(bundle):
    import mesh_io

    raw = mesh_io.load_mesh(bundle.entry["path"])
    if raw["colors"] is None or mesh_io.mesh_digest(raw) != bundle.entry["digest"]:
        raise ValueError("expected a bound colour mesh")
    colors = raw["colors"]
    del raw
    n = len(bundle.f)
    excess = np.empty(n, np.float32)
    for start in range(0, n, 200000):
        sl = slice(start, start + 200000)
        excess[sl] = green(colors[bundle.f[sl]]).mean(axis=1)
    with np.load(bundle.folder / "review/A_04_mesh_attributes.npz") as z:
        views = z["all_class_view_count"]
    if views.shape != (n, 8) or np.any(
        views > bundle.data["valid_view_count"][:, None]
    ):
        raise ValueError("invalid per-class votes")
    return excess, views


def derive(data, patch):
    lab = data["label_id"].copy()
    ev = data["evidence_type"].copy()
    if (
        patch.dtype != np.bool_
        or patch.shape != lab.shape
        or not np.all(np.isin(lab[patch], [2, 4, 5]))
        or (ev[patch] == 0).any()
        or np.any(data["roof_patch"][patch] > 0)
    ):
        raise ValueError("protected surface in crown proposal")
    lab[patch] = 3
    ev[patch] = 2
    return lab, ev


def mixed_candidates(label, protected, views, excess, opts):
    """A second path for non-planar crowns, never used to seed a new footprint."""
    return (
        ~protected
        & np.isin(label, [2, 4, 5])
        & (views[:, 3] > 0)
        & (views[:, 1] == 0)
        & (excess >= opts["context_excess_green"])
    )


def propose(v, f, data, g, terrain, excess, views, opts):
    label = data["label_id"]
    hit = terrain["face"]
    top = terrain["top"]
    z = terrain["terrain"]
    height = top - z
    ok = (hit >= 0) & np.isfinite(z) & (terrain["spread"] <= opts["max_ground_sigma_m"])
    i = hit.clip(min=0)
    # Protect every geometric roof candidate, not just instances passing its class gate.
    protected = (data["roof_patch"] > 0) | np.isin(label, [0, 1, 6, 7])
    eligible = (
        evidence(
            label, views[:, 3], views[:, 1], data["valid_view_count"], excess, opts
        )
        & ~protected
    )
    strong = (
        ok & eligible[i] & (height >= opts["min_top_m"]) & (height <= opts["max_top_m"])
    )
    good = ok & ~protected[i] & ((excess[i] >= opts["excess_green"]) | (label[i] == 3))
    crown, support = coherent(g, top, height, strong, good, opts)
    candidate = mixed_candidates(label, protected, views, excess, opts)
    # Demand relief within the elevated footprint itself, not merely a step to the street.
    hi = nd.maximum_filter(np.where(crown, top, -np.inf), size=5)
    lo = nd.minimum_filter(np.where(crown, top, np.inf), size=5)
    section_ok = (
        crown
        & (hi - lo >= opts["context_min_relief_m"])
        & (support >= opts["context_min_neighbors"])
    )
    mixed = np.zeros(len(f), bool)
    patch = np.zeros(len(f), bool)
    current = np.zeros(len(f), bool)
    for start in range(0, len(f), 200000):
        stop = min(start + 200000, len(f))
        use = (
            np.flatnonzero(
                (
                    eligible[start:stop]
                    | candidate[start:stop]
                    | (label[start:stop] == 3)
                )
                & ~protected[start:stop]
            )
            + start
        )
        if not len(use):
            continue
        p = v[f[use]].mean(axis=1)
        y, x, inside = locations(p[:, :2], g)
        h = p[:, 2] - z[y, x]
        section = (
            inside
            & (h >= opts["ground_gap_m"])
            & (h <= opts["max_top_m"])
            & crown[y, x]
        )
        mixed[use] = (
            section
            & section_ok[y, x]
            & candidate[use]
            & ~eligible[use]
            & (h >= opts["context_min_top_m"])
        )
        current[use] = section & ((label[use] == 3) | eligible[use] | mixed[use])
        patch[use] = section & (label[use] != 3) & (eligible[use] | mixed[use])
    lab, ev = derive(data, patch)
    if (
        not np.array_equal(lab == 0, label == 0)
        or np.any(current & (lab != 3))
        or (patch & ~current).any()
    ):
        raise ValueError("inconsistent crown")
    visible = ok & crown & current[i]
    return dict(
        crown=visible,
        footprint=crown,
        top_support=support,
        seed=strong,
        contextual=mixed,
        woody_faces=current,
        inferred=patch,
        label_id=lab,
        evidence_type=ev,
    )


def run(manifest, folder, survey, options, out):
    opts = json.loads(options.read_text())
    bundle = read(manifest, folder)
    g, terrain = load_survey(survey, bundle)
    excess, views = channels(bundle)
    arrays = propose(bundle.v, bundle.f, bundle.data, g, terrain, excess, views, opts)
    patch = arrays["inferred"]
    after = arrays["label_id"]
    before = bundle.data["label_id"]
    summary = dict(
        inferred=int(patch.sum()),
        contextual=int(arrays["contextual"].sum()),
        crown_m2=float(arrays["crown"].sum() * g["step"] ** 2),
        elevated_wood_faces=int(arrays["woody_faces"].sum()),
        from_labels=np.bincount(before[patch], minlength=8).tolist(),
        unknown=[int(np.count_nonzero(x == 0)) for x in (before, after)],
        roof_protected=int((bundle.data["roof_patch"] > 0).sum()),
    )
    out.mkdir(parents=True, exist_ok=False)
    path = out / "canopy.npz"
    np.savez_compressed(path, **arrays)
    info = dict(
        coverage=digest(survey / "survey.json"),
        binding=bundle.binding,
        code=digest(Path(__file__)),
        options=opts,
        grid=g,
        summary=summary,
        sha256=digest(path),
        note="Training imagery and surface proposal only. Never use footprint as an observed ground layer.",
    )
    (out / "canopy.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    print(summary)


def load(directory, survey, bundle):
    info = json.loads((directory / "canopy.json").read_text())
    path = directory / "canopy.npz"
    if (
        info["coverage"] != digest(survey / "survey.json")
        or info["binding"] != bundle.binding
        or digest(path) != info["sha256"]
    ):
        raise ValueError("unbound canopy")
    with np.load(path) as a:
        fields = dict(a)
    lab, ev = derive(bundle.data, fields["inferred"])
    if not (
        np.array_equal(fields["label_id"], lab)
        and np.array_equal(fields["evidence_type"], ev)
    ):
        raise ValueError("invalid proposal")
    return fields


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "folder", "survey", "options", "out"):
        ap.add_argument(name, type=Path)
    run(**vars(ap.parse_args()))
