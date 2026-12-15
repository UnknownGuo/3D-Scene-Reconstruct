"""Audit every local XY tile of a seven-class candidate without filling any cell.

This is a footprint check. Use the 3-D body inventory for facade measurements.
A spatial bin is a reporting unit; a 3-D face may cross its edges. These edges
are NOT the boundaries of overlapping COLMAP covisibility groups.
"""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from scratch.m3.qa.surface_audit import region_codes, REGIONS
from scratch.m3.refine.geometry import grid_data
from scratch.m3.refine.terrain_grid import load_survey
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest

KEYS = ("total", "missing", "unknown", "observed", "inferred")
ZONES = ("EC", "outside", "E", "C", "semantic")


def verify(root, coverage):
    from common import ClassTable, load_vocab

    p = root / "product"
    d = load_json(p / "manifest.json")
    t = load_json(root / "terrain/survey.json")
    manifest = root / "bound/mesh_manifest.json"
    table = ClassTable(
        load_vocab(
            Path(__file__).resolve().parents[3] / "configs/scene_vocab_macro7.json"
        )
    )
    if (
        d["binding"] != t["binding"]
        or d["coverage"] != t["coverage"]
        or d["coverage"] != digest(coverage / "coverage_masks.npz")
        or d["binding"]["manifest"] != digest(manifest)
        or d["outputs"]["faces.npz"] != digest(p / "faces.npz")
        or d["classes"] != ["unknown", *table.classes]
        or d["palette"] != table.palette().tolist()
        or d["evidence"] != ["unknown", "observed", "inferred"]
        or d["unit"] != "m"
        or d["up"] != "z"
    ):
        raise ValueError("incompatible survey, labels or coordinate frame")
    e = load_json(manifest)["meshes"]["A"]
    with np.load(p / "faces.npz", allow_pickle=False) as z:
        if (
            not np.array_equal(z["source_face_count"], [d["faces"]])
            or d["faces"] != e["faces"]
            or not np.array_equal(z["source_digest"], [e["digest"]])
            or not np.array_equal(z["vocab_sha256"], [table.digest])
            or not np.array_equal(z["classes"], table.classes)
            or not np.array_equal(z["matrix"], d["source_to_local"])
            or not np.array_equal(z["matrix"], e["transform"]["matrix"])
        ):
            raise ValueError("unbound face attributes")
        lab = z["label_id"]
        ev = z["evidence_type"]
    if lab.shape != (d["faces"],):
        raise ValueError("incorrect label count")
    g, a = load_survey(
        root / "terrain", SimpleNamespace(binding=d["binding"], f=range(d["faces"]))
    )
    reg = region_codes(*grid_data(coverage), g)
    return d, g, a, reg, *raster(a["face"], lab, ev)


def raster(face, labels, ev):
    if (
        face.ndim != 2
        or not face.size
        or face.dtype.kind != "i"
        or not labels.size
        or face.min() < -1
        or face.max() >= labels.size
        or labels.ndim != 1
        or ev.shape != labels.shape
        or labels.dtype.kind not in "iu"
        or ev.dtype.kind not in "iu"
        or labels.min() < 0
        or labels.max() > 7
        or ev.min() < 0
        or ev.max() > 2
        or not np.array_equal(labels == 0, ev == 0)
    ):
        raise ValueError("invalid face map or class evidence")
    valid = face >= 0
    return np.where(valid, labels[face], 8).astype("u1"), np.where(
        valid, ev[face], 0
    ).astype("u1")


def count(lab, ev, cell):
    k = (
        np.bincount(3 * lab.ravel().astype(int) + ev.ravel(), minlength=27).reshape(
            9, 3
        )
        * cell
    )
    return dict(
        total=float(k.sum()),
        missing=float(k[8, 0]),
        unknown=float(k[0, 0]),
        observed=float(k[:, 1].sum()),
        inferred=float(k[:, 2].sum()),
        classes=k[:8].sum(1).tolist(),
        class_evidence=k[:8].tolist(),
    )


def validate(z, expected):
    for name, values in z.items():
        if (
            any(
                not np.allclose(values[k], expected[name][k], rtol=0, atol=1e-6)
                for k in (*KEYS, "classes", "class_evidence")
            )
            or abs(sum(values[k] for k in KEYS[1:]) - values["total"]) > 1e-6
        ):
            raise ValueError("incorrect product footprint " + name)
    for k in (*KEYS, "classes", "class_evidence"):
        if not np.allclose(
            np.asarray(z["EC"][k]) + z["outside"][k], z["E"][k], rtol=0, atol=1e-6
        ):
            raise ValueError("core and periphery must partition E")


def regions(lab, ev, reg, cell, expected):
    out = {}
    for key in ZONES:
        ok = np.isin(reg, REGIONS[key])
        out[key] = count(lab[ok], ev[ok], cell)
    validate(out, expected)
    return out


def axis(x0, n, step, width):
    x = x0 + (np.arange(n) + 0.5) * step
    idx = np.floor(x / width).astype(int)
    dist = np.abs(x - width * np.rint(x / width))
    return [
        (int(i), slice(int(j[0]), int(j[-1]) + 1))
        for i in np.unique(idx)
        for j in [np.flatnonzero(idx == i)]
    ], dist


def options(opt, step):
    w, b, frac = map(float, (opt["tile_m"], opt["band_m"], opt["partial_below"]))
    if (
        not np.isfinite([step, w, b, frac]).all()
        or step <= 0
        or b < step
        or 4 * b >= w
        or not 0 < frac <= 1
    ):
        raise ValueError("invalid audit parameters")
    return w, b, frac


def describe(lab, ev, h, cell):
    d = count(lab, ev, cell)
    building = (lab == 1) & np.isfinite(h)
    return {
        **{k: d[k] for k in KEYS},
        "classes": d["classes"],
        "building_height_support_m2": float(building.sum() * cell),
        "building_p95_m": float(np.percentile(h[building], 95))
        if building.any()
        else None,
    }


def ratio(d, k):
    return d[k] / d["total"] if d["total"] else None


def rankings(records):
    def highest(sub, val):
        valid = [x for x in sub if val(x) is not None]
        if not valid:
            return None
        x = max(valid, key=val)
        return dict(tile=x["tile"], value=val(x), area_m2=x["total"])

    def gap(x):
        a, b = x["boundary"], x["control"]
        if not a["total"] or not b["total"]:
            return None
        return ratio(a, "missing") - ratio(b, "missing")

    return {
        tag: {
            "most_missing_m2": highest(sub, lambda x: x["missing"]),
            "missing_fraction": highest(sub, lambda x: ratio(x, "missing")),
            "unknown_fraction": highest(sub, lambda x: ratio(x, "unknown")),
            "wood_fraction": highest(sub, lambda x: x["classes"][3] / x["total"]),
            "building_p95_m": highest(sub, lambda x: x["building_p95_m"]),
            "least_observed": highest(sub, lambda x: 1 - ratio(x, "observed")),
            "largest_boundary_missing_delta": highest(sub, gap),
        }
        for tag, sub in (
            ("all", records),
            ("larger", [x for x in records if not x["partial"]]),
            ("smaller", [x for x in records if x["partial"]]),
        )
    }


def partition(g, reg, lab, ev, height, z, opt):
    step = g["step"]
    w, b, frac = options(opt, step)
    if any(x.shape != (g["ny"], g["nx"]) for x in (reg, lab, ev, height)):
        raise ValueError("misaligned raster")
    cell = step**2
    ax, dx = axis(g["x0"], g["nx"], step, w)
    ay, dy = axis(g["y0"], g["ny"], step, w)
    records = []
    for y, j in ay:
        for x, i in ax:
            take = np.isin(reg[j, i], REGIONS["outside"])
            if not take.any():
                continue
            labels, e, h = [v[j, i][take] for v in (lab, ev, height)]
            d = describe(labels, e, h, cell)
            near = np.minimum(dy[j, None], dx[None, i])[take]
            for key, mask in (
                ("boundary", near < b),
                ("control", (near >= b) & (near < 2 * b)),
            ):
                part = count(labels[mask], e[mask], cell)
                d[key] = {k: part[k] for k in KEYS}
            d.update(tile=[x, y], partial=d["total"] < w * w * frac)
            records.append(d)
    for k in (*KEYS, "classes"):
        if not np.allclose(
            sum(
                (np.asarray(r[k]) for r in records),
                np.zeros_like(z["outside"][k], dtype=float),
            ),
            z["outside"][k],
            rtol=0,
            atol=1e-6,
        ):
            raise ValueError("tile omission or double count: " + k)
    strips = {
        s: {k: sum(x[s][k] for x in records) for k in KEYS}
        for s in ("boundary", "control")
    }
    return dict(
        records=records,
        rankings=rankings(records),
        counts=dict(total=len(records), partial=sum(x["partial"] for x in records)),
        strips=strips,
    )


def write_map(path, reg, lab, palette, zone):
    take = np.isin(reg, REGIONS[zone])
    iy, ix = np.where(take)
    if not len(ix):
        raise ValueError("empty region")
    sub = np.s_[iy.min() : iy.max() + 1, ix.min() : ix.max() + 1]
    # Keep all empty cells and everything outside the region white.
    lut = np.array([*palette, [255, 255, 255]], dtype=np.uint8)
    if lut.shape != (9, 3) or len(np.unique(lut, axis=0)) != 9 or lut[0].any():
        raise ValueError("ambiguous palette")
    codes = np.where(take[sub], lab[sub], 8)[::-1]
    rgb = lut[codes]
    Image.fromarray(rgb).save(path)
    with Image.open(path) as img:
        if not np.array_equal(np.asarray(img), rgb):
            raise ValueError("incorrect image round-trip")
    return dict(
        width=rgb.shape[1],
        height=rgb.shape[0],
        sha256=digest(path),
        counts=np.bincount(lab[take], minlength=9).tolist(),
    )


def run(root, coverage, config, out):
    if out.exists():
        raise FileExistsError(out)
    opt = load_json(config)
    d, g, t, reg, lab, ev = verify(root, coverage)
    z = regions(lab, ev, reg, g["step"] ** 2, d["sky_m2"])
    tiles = partition(g, reg, lab, ev, t["top"] - t["terrain"], z, opt)
    out.mkdir(parents=True)
    maps = {
        k: write_map(out / f"top_{k}.png", reg, lab, d["palette"], k)
        for k in ["E", "EC"]
    }
    for k, v in maps.items():
        if not np.allclose(
            np.array(v["counts"]) * g["step"] ** 2,
            [*z[k]["classes"], z[k]["missing"]],
            rtol=0,
            atol=1e-6,
        ):
            raise ValueError("map counts differ from measured areas")
    result = dict(
        version=1,
        code=digest(Path(__file__)),
        config=opt,
        bindings={
            n: digest(root / n)
            for n in ("product/manifest.json", "terrain/survey.json")
        },
        coverage=d["coverage"],
        grid_step_m=g["step"],
        classes=d["classes"],
        areas_m2=z,
        tiles=tiles,
        maps=maps,
        scope="Topmost surface at cell centres. Tile indices are floor(local XY / width), not fusion groups. Boundary bands use nearest XY grid line. Height proxy uses supported building cells only. Rankings are for inspection, not acceptance.",
    )
    publish(out / "zones.json", result)
    print(
        tiles["counts"],
        {key: {k: z[key][k] for k in KEYS} for key in ("E", "EC", "outside")},
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "coverage", "config", "out"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
