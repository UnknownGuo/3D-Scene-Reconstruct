"""Reversible relative atlas of the original top-hit surface, with no infill.

Little-endian 16-bit values. Zero is outside the effective domain. Bits 0..3
are (label + 1) with 8 for no surface, 4..5 evidence, 6 core, and 7..15 the
candidate ID for building/vehicle cells only. No world origin or source IDs.
"""

import argparse
import base64
from pathlib import Path
import zlib

import numpy as np
from PIL import Image

from scratch.m3.qa import zone_summary as zs, core_checkpoints as ck
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest


def bounds(mask):
    if mask.ndim != 2 or not mask.any():
        raise ValueError("empty map")
    y, x = np.where(mask)
    return [
        int(i) for i in (x.min(), y.min(), x.max() - x.min() + 1, y.max() - y.min() + 1)
    ]


def crop(a, box):
    x, y, w, h = box
    return a[y : y + h, x : x + w]


def pack(reg, lab, ev, idx):
    if (
        reg.ndim != 2
        or not reg.size
        or any(
            a.shape != reg.shape or a.dtype.kind not in "iu" or a.min() < 0
            for a in (reg, lab, ev, idx)
        )
        or reg.max() > 7
        or lab.max() > 8
        or ev.max() > 2
        or idx.max() >= 512
        or not np.array_equal((lab == 8) | (lab == 0), ev == 0)
        or ((idx > 0) & ~np.isin(lab, [1, 7])).any()
    ):
        raise ValueError("invalid top samples")
    good = (reg & 1) > 0
    raw = (
        (lab.astype("<u2") + 1)
        | (ev.astype("<u2") << 4)
        | ((reg.astype("<u2") & 2) << 5)
        | (idx.astype("<u2") << 7)
    )
    box = bounds(good)
    top = crop(np.where(good, raw, 0), box)[::-1].copy().astype("<u2")
    return top, box


def unpack(a):
    valid = a != 0
    lab = np.where(valid, (a & 15) - 1, 8).astype("u1")
    ev = ((a >> 4) & 3).astype("u1")
    core = (a & 64) > 0
    owner = a >> 7
    if (
        (lab > 8).any()
        or (ev > 2).any()
        or ((owner > 0) & ~np.isin(lab, [1, 7])).any()
        or not np.array_equal((lab == 0) | (lab == 8), ev == 0)
    ):
        raise ValueError("invalid cell encoding")
    return valid, core, lab, ev, owner


def object_tops(top, rows, tiles):
    ok, core, lab, ev, owner = unpack(top)
    result = []
    for code, label in (("C", 1), ("V", 7)):
        metas = [v for v in rows if v["label"] == label]
        band = ok & (lab == label)
        ix = owner[band]
        if not len(ix) or ix.max() > len(metas):
            raise ValueError("unknown top candidate")
        masks = [band, band & core, band & (ev == 1)]
        total, inside, measured = [
            np.bincount(owner[m], minlength=len(metas) + 1) for m in masks
        ]
        for i, row in enumerate(metas, 1):
            name = f"C{i:02}" if code == "C" else f"V{i:03}"
            if (
                name != row["code"]
                or (not row["observed"] and measured[i])
                or row["faces"] != row["observed"] + row["inferred"]
            ):
                raise ValueError("objects do not match evidence")
            if label == 1:
                t = tiles[i - 1]
                if t["id"] != name or total[i] != t["n"] or inside[i] != t["core"]:
                    raise ValueError("building tile disagreement")
            result.append(
                dict(
                    id=name,
                    cells=int(total[i]),
                    core=int(inside[i]),
                    observed=int(measured[i]),
                    faces=row["faces"],
                    observed_faces=row["observed"],
                )
            )
    return result


def validate_map(top, table, ref, m):
    valid, core, lab, ev, _ = unpack(top)
    for k, mask in [("E", valid), ("EC", core), ("outside", valid & ~core)]:
        rec = zs.count(lab[mask], ev[mask], ref["grid_step_m"] ** 2)
        if rec != ref["areas_m2"][k]:
            raise ValueError("wrong area " + k)
        if k == "outside":
            continue
        key = table / f"top_{k}.png"
        if digest(key) != ref["maps"][k]["sha256"]:
            raise ValueError("changed original map")
        colors = np.array(m["palette"] + [[255, 255, 255]], "u1")
        with Image.open(key) as img:
            if not np.array_equal(
                np.asarray(img), colors[crop(np.where(mask, lab, 8), bounds(mask))]
            ):
                raise ValueError("map orientation or labels changed")


def run(root, coverage, table, packdir, tiles, out):
    if out.exists():
        raise FileExistsError(out)
    m, g, t, reg, labels, ev = zs.verify(root, coverage)
    ref = load_json(table / "zones.json")
    info = load_json(packdir / "report.json")
    book = packdir / "data/objects.json"
    checks = load_json(tiles)
    cat = load_json(root / "bodies/catalog.json")
    product = digest(root / "product/manifest.json")
    if (
        g["step"] != 0.5
        or ref["grid_step_m"] != g["step"]
        or ref["classes"] != m["classes"]
        or ref["code"] != digest(Path(zs.__file__))
        or ref["bindings"]["product/manifest.json"] != product
        or ref["bindings"]["terrain/survey.json"]
        != digest(root / "terrain/survey.json")
        or info["product"] != product
        or info["catalog"] != digest(book)
        or checks["product"] != product
        or cat["sha256"] != digest(root / "bodies/cores.npz")
        or m["inputs"]["bodies/catalog.json"] != digest(root / "bodies/catalog.json")
    ):
        raise ValueError("input revision mismatch")
    zs.validate(ref["areas_m2"], m["sky_m2"])
    with (
        np.load(root / "bodies/cores.npz") as c,
        np.load(root / "product/faces.npz") as z,
    ):
        b = c["candidate"]
        v = z["vehicle_candidate_id"]
        lab = z["label_id"]
        ck.membership(cat["candidates"], lab, b, z["building_instance_id"])
        if v.shape != lab.shape or v.min() < 0 or ((v > 0) & (lab != 7)).any():
            raise ValueError("vehicle ownership drift")
    face = t["face"]
    idx = np.where(face >= 0, (v + b)[face], 0)
    top, box = pack(reg, labels, ev, idx)
    ok, core, actual, evidence, owner = unpack(top)
    for a, original in [
        (ok, (reg & 1) > 0),
        (core, (reg & 3) == 3),
        (owner, idx),
        (actual, labels),
        (evidence, ev),
    ]:
        if not np.array_equal(a[ok], crop(original, box)[::-1][ok]):
            raise ValueError("lost surface")
    if int(ok.sum()) != int(np.count_nonzero(reg & 1)):
        raise ValueError("unaccounted region")
    validate_map(top, table, ref, m)
    rows = load_json(book)["rows"]
    details = object_tops(top, rows, checks["groups"])
    data = base64.b64encode(zlib.compress(top.tobytes(), 9)).decode("ascii")
    if not np.array_equal(
        np.frombuffer(zlib.decompress(base64.b64decode(data)), "<u2").reshape(
            top.shape
        ),
        top,
    ):
        raise ValueError("bad compressed data")
    out.mkdir(parents=True)
    payload = out / "atlas_cells.json"
    publish(
        payload,
        dict(
            width=top.shape[1],
            height=top.shape[0],
            core=bounds(core),
            palette=m["palette"],
            objects=details,
            step=g["step"],
            encoding="u16le-zlib-v1",
            data=data,
        ),
    )
    groups = {}
    for k in ("C", "V"):
        r = [d for d in details if d["id"].startswith(k)]
        groups[k] = dict(
            total=len(r),
            top=sum(v["cells"] > 0 for v in r),
            core=sum(v["core"] > 0 for v in r),
            any_observed_top=sum(v["observed"] > 0 for v in r),
            cells=sum(v["cells"] for v in r),
            observed_cells=sum(v["observed"] for v in r),
            no_3d_observation=sum(v["observed_faces"] == 0 for v in r),
        )
    print("objects", groups, flush=True)
    publish(
        out / "report.json",
        dict(
            code=digest(Path(__file__)),
            product=product,
            tiles=digest(tiles),
            bundle=digest(packdir / "report.json"),
            zones=digest(table / "zones.json"),
            payload=digest(payload),
            counts=groups,
            active=int(ok.sum()),
            core=int(core.sum()),
            dimensions=list(top.shape),
            note="Original top hits at half-metre centres. No top sample does not establish that an object is missing in 3D. Core and outer areas partition the effective domain. Relative coordinates only.",
        ),
    )
    print("relative cell map", digest(payload), payload.stat().st_size)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "coverage", "table", "packdir", "tiles", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
