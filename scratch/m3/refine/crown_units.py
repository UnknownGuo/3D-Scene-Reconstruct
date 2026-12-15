"""Extract supported crown units and groups. No inferred trunk count or guessed lower canopy."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as nd
from skimage.morphology import h_maxima
from skimage.segmentation import watershed

from scratch.m3.qa.scene_bundle import groups
from scratch.m3.refine.geometry import contains, grid_data, stats
from scratch.m3.refine.terrain_grid import xy_of
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest

CONNECT = np.ones((3, 3), bool)


def smooth(z, mask, sigma):
    # Zero weight outside the observed top footprint, including internal holes.
    ys = nd.gaussian_filter(
        np.where(mask, z, 0.0).astype(float), sigma, mode="constant"
    )
    w = nd.gaussian_filter(mask.astype(float), sigma, mode="constant")
    return np.divide(ys, w, out=np.zeros_like(ys), where=mask & (w > 0))


def basins(surface, mask, prominence, minsep, minimum):
    if (
        not mask.any()
        or np.any(~np.isfinite(surface[mask]))
        or prominence <= 0
        or minsep <= 0
    ):
        raise ValueError("invalid crown component")
    field = np.pad(np.where(mask, surface, 0.0), 1)
    maxima = (
        h_maxima(field, prominence, footprint=CONNECT)[1:-1, 1:-1].astype(bool) & mask
    )
    blobs, n = nd.label(maxima, structure=CONNECT)
    peaks = []
    for i in range(1, n + 1):
        y, x = np.nonzero(blobs == i)
        peak = surface[y, x].max()
        positions = np.flatnonzero(surface[y, x] == peak)
        d = (x[positions] - np.mean(x)) ** 2 + (y[positions] - np.mean(y)) ** 2
        ix = positions[np.argmin(d)]
        peaks.append((-float(peak), int(y[ix]), int(x[ix])))
    if not peaks:
        y, x = np.unravel_index(np.argmax(np.where(mask, surface, -np.inf)), mask.shape)
        peaks = [(-float(surface[y, x]), int(y), int(x))]
    chosen = []
    for _, y, x in sorted(peaks):
        if all((y - j) ** 2 + (x - i) ** 2 >= minsep**2 for j, i in chosen):
            chosen.append((y, x))
    while len(chosen) > 1:
        marks = np.zeros(mask.shape, np.int32)
        for i, loc in enumerate(chosen, 1):
            marks[loc] = i
        parts = watershed(-surface, markers=marks, mask=mask, connectivity=CONNECT)
        size = np.bincount(parts[mask], minlength=len(chosen) + 1)[1:]
        if min(size) >= minimum:
            return parts, len(chosen)
        # Keep the global maximum if all tentative subdivisions are tiny.
        chosen = [p for p, n in zip(chosen, size) if n >= minimum] or chosen[:1]
    return mask.astype(np.int32), 1


def units(g, flat, height, opt):
    step = g["step"]
    size = (g["ny"], g["nx"])
    h = np.full(size, np.nan, np.float32)
    if len(flat) != len(height) or (
        len(flat) > 0
        and (flat.min() < 0 or flat.max() >= h.size or np.any(np.diff(flat) <= 0))
    ):
        raise ValueError("ambiguous footprint")
    h.ravel()[flat] = height
    valid = np.isfinite(h) & (h > 0)
    component, n = nd.label(valid, structure=CONNECT)
    minimum = int(np.ceil(opt["minimum_m2"] / step**2))
    if (
        minimum < 1
        or opt["smooth_sigma_m"] <= 0
        or opt["check_prominence_m"] <= opt["prominence_m"]
    ):
        raise ValueError("invalid canopy parameters")
    labels = np.zeros(size, np.int32)
    info = [None]
    for k, sl in enumerate(nd.find_objects(component), 1):
        mask = component[sl] == k
        if mask.sum() < minimum:
            continue
        z = smooth(h[sl], mask, opt["smooth_sigma_m"] / step)
        (parts, n1), (alternate, n2) = [
            basins(z, mask, opt[key], opt["min_separation_m"] / step, minimum)
            for key in ["prominence_m", "check_prominence_m"]
        ]
        if not np.array_equal(parts > 0, mask):
            raise ValueError("lost crown cells")
        same = n1 == n2 and np.array_equal(parts, alternate)
        kind = (
            ("isolated" if n1 == 1 else "cluster_part") if same else "ambiguous_split"
        )
        labels[sl][mask] = parts[mask] + len(info) - 1
        info.extend(
            [dict(component=k, split=n1, alternate=n2, kind=kind) for _ in range(n1)]
        )
    return labels.ravel()[flat], component.ravel()[flat], info


def bounds(xy, step):
    # Minimum-area rectangle includes the cell edges, not just centre points.
    origin = xy.mean(0)
    pts = (
        xy[:, None]
        - origin
        + np.array([[-1.0, -1], [-1, 1], [1, 1], [1, -1]]) * (step / 2)
    )
    (x, y), (w, h), angle = cv2.minAreaRect(pts.reshape(-1, 2).astype(np.float32))
    if w < h:
        w, h, angle = h, w, angle + 90.0
    return dict(
        cx=float(x + origin[0]),
        cy=float(y + origin[1]),
        length_m=float(w),
        width_m=float(h),
        yaw_deg=float(angle % 180),
    )


def profile(top, span, step, pixel_area):
    if step <= 0:
        raise ValueError("invalid profile step")
    # Only integrate columns where both sides are classified as woody.
    ok = np.isfinite(top) & np.isfinite(span)
    if not ok.any():
        return []
    z1 = top[ok][:, None].astype(float)
    z0 = z1 - span[ok][:, None].astype(float)
    if (z0 < 0).any() or (z0 >= z1).any():
        raise ValueError("invalid bracket")
    levels = np.arange(0, z1.max(), step)
    volume = (np.minimum(levels + step, z1) - np.maximum(levels, z0)).clip(min=0)
    return (volume.sum(axis=0) * pixel_area).tolist()


def rows(a, g, labels, component, info, core, domain, opt):
    xy = xy_of(a["flat"], g)
    pixel_area = g["step"] ** 2
    summaries = []
    bins = []
    for k, ix in groups(labels):
        paired = np.isfinite(a["thickness"][ix])
        direct = a["status"][ix] == 1
        d = a["height"][ix]
        both = a["thickness"][ix]
        if not (component[ix] == info[k]["component"]).all():
            raise ValueError("component crossing")
        qualified = paired.sum() >= opt["min_columns"]
        spans = stats(both[paired]) if qualified else {}
        r = dict(
            unit=k,
            **info[k],
            **bounds(xy[ix], g["step"]),
            area_m2=float(len(ix) * pixel_area),
            core_m2=float(core[ix].sum() * pixel_area),
            in_E_m2=float(domain[ix].sum() * pixel_area),
            ground_p50_m=float(np.median(a["ground"][ix])),
            height_p50_m=float(np.median(d)),
            height_p95_m=float(np.percentile(d, 95)),
            height_max_m=float(np.max(d)),
            top_observed_cells=int(np.sum(a["evidence"][ix, 0] == 1)),
            cells=len(ix),
            paired_cells=int(paired.sum()),
            direct_cells=int(direct.sum()),
            paired_fraction=float(paired.mean()),
            shell_only_cells=int(np.sum(a["status"][ix] == 3)),
            span_p05_m=spans.get("p5"),
            span_p50_m=spans.get("p50"),
            span_p95_m=spans.get("p95"),
        )
        hist = profile(d, both, opt["profile_step_m"], pixel_area)
        r["paired_envelope_m3"] = sum(hist) if hist else None
        bins.extend(
            dict(unit=k, z0_m=j * opt["profile_step_m"], volume_m3=v)
            for j, v in enumerate(hist)
            if v > 0
        )
        summaries.append(r)
    return summaries, bins


def run(root, coverage, options, out):
    folder = root / "columns"
    meta = load_json(folder / "columns.json")
    grid = meta["grid"]
    cfg = load_json(options)
    file = folder / "columns.npz"
    if (
        meta["sha256"] != digest(file)
        or meta["patch"] != digest(root / "patch/vote.json")
        or meta["terrain"] != digest(root / "terrain/survey.json")
        or load_json(root / "terrain/survey.json")["coverage"]
        != digest(coverage / "coverage_masks.npz")
    ):
        raise ValueError("wrong canopy or coverage")
    with np.load(file) as f:
        a = dict(f)
    lab, comp, info = units(grid, a["flat"], a["height"], cfg)
    g, reg = grid_data(coverage)
    xy = xy_of(a["flat"], grid)
    core, domain = [contains(xy, g, reg[k]) for k in ("C", "E")]
    units_table, profiles = rows(a, grid, lab, comp, info, core, domain, cfg)
    out.mkdir(parents=True, exist_ok=False)
    arrays = out / "units.npz"
    # Indexed by the same half-metre cells as columns.npz. Zero = unresolved.
    np.savez_compressed(
        arrays, unit=lab, component=comp, flat=a["flat"], in_core=core, in_E=domain
    )
    outputs = {arrays.name: digest(arrays)}
    for name, table in [("crowns.csv", units_table), ("profile.csv", profiles)]:
        dst = out / name
        with dst.open("w", newline="") as fp:
            keys = (
                table[0].keys()
                if table
                else (
                    ["unit"] if name == "crowns.csv" else ["unit", "z0_m", "volume_m3"]
                )
            )
            w = csv.DictWriter(fp, fieldnames=keys)
            w.writeheader()
            w.writerows(table)
        outputs[name] = digest(dst)
    summary = dict(
        candidates=len(units_table),
        groups=len(set(q["component"] for q in units_table)),
        isolated=sum(q["kind"] == "isolated" for q in units_table),
        ambiguous=sum(q["kind"] == "ambiguous_split" for q in units_table),
        core_touching=sum(q["core_m2"] > 0 for q in units_table),
        span_reported=sum(q["span_p50_m"] is not None for q in units_table),
        covered_m2=float((lab > 0).sum() * grid["step"] ** 2),
        unassigned_m2=float((lab == 0).sum() * grid["step"] ** 2),
    )
    publish(
        out / "catalog.json",
        dict(
            summary=summary,
            code=digest(Path(__file__)),
            options=cfg,
            columns=digest(folder / "columns.json"),
            outputs=outputs,
            notes=[
                "Units describe tree crowns or parts of clusters, not stems. Counts are not tree counts.",
                "Crown dimensions include occupied cell footprints only. No canopy holes were closed.",
                "Profiles integrate observed or inferred woody pairs only in metres above local ground.",
                "No extrapolation of missing undersides, leaf density, RF coefficients or true biomass.",
            ],
        ),
    )
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["root", "coverage", "options", "out"]:
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
