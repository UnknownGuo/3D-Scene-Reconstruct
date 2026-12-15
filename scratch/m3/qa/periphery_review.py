"""Select reproducible periphery checks without synthesizing surfaces.

Use the ordinal IDs of zone_summary, but join by tile coordinates. Output a
public coordinate-free table and a separate *private* list of real first hits.
The held-out photographs play no part in the choice of tiles or pixels.
"""

from pathlib import Path
import argparse
import numpy as np
from scipy import ndimage as ndi

from scratch.m3.qa import zone_summary as zs, coarse_trace as trace
from scratch.m3.refine.terrain_grid import xy_of
from scratch.m3.train_workspace import digest
from scratch.m3.rf.solve import load_json, publish


def ratio(n, d):
    return n / d if d else None


def scores(t, a, i, cut):
    if (
        t["total"] <= 0
        or a["cells"] * cut != t["total"]
        or a["missing"] * cut != t["missing"]
    ):
        raise ValueError("area ledger mismatch")
    s = a["sight"]
    b = s["by_tolerance"][1]
    n = b["at_least_three_measured"]
    more = b["majority_nearer"]
    if not (0 <= more <= n <= s["sites"]):
        raise ValueError("inadmissible sight count")
    return dict(
        id=f"P{i:02d}",
        partial=t["partial"],
        total_m2=t["total"],
        missing_m2=t["missing"],
        unknown_m2=t["unknown"],
        observed_m2=t["observed"],
        inferred_m2=t["inferred"],
        high_m=t["building_p95_m"],
        tree_m2=t["classes"][3],
        sites=s["sites"],
        multiple=n,
        nearer=more,
        transition=a["transition"],
        jump=a["transition_jump"],
        flat_transition=a["flat_transition"],
        flat_jump=a["flat_transition_jump"],
        no_depth_or_fusion_m2=a["ledger"]["gap_no_depth_or_fusion"] * cut,
        unrepresented=ratio(s["sites"] - n, s["sites"]),
        foreground=ratio(more, n),
        missing_rate=ratio(t["missing"], t["total"]),
        unknown_rate=ratio(t["unknown"], t["total"]),
        observed_rate=ratio(t["observed"], t["total"]),
        tree_rate=ratio(t["classes"][3], t["total"]),
    )


def join(z, a, cell):
    by = {tuple(x["tile"]): x for x in a}
    if (
        not z
        or len(z) != len(a)
        or len(by) != len(a)
        or {tuple(x["tile"]) for x in z} != set(by)
        or list(map(lambda x: x["tile"][::-1], z)) != sorted(x["tile"][::-1] for x in z)
    ):
        raise ValueError("tile identity/order mismatch")
    rows = [scores(t, by[tuple(t["tile"])], i, cell) for i, t in enumerate(z, 1)]
    for part in (False, True):
        subset = [r for r in rows if r["partial"] == part]
        for key in (
            "missing_rate",
            "missing_m2",
            "unknown_rate",
            "observed_rate",
            "high_m",
            "tree_rate",
            "foreground",
            "unrepresented",
            "flat_jump",
        ):
            good = [r for r in subset if r[key] is not None]
            if not good:
                continue
            best = (min if key == "observed_rate" else max)(r[key] for r in good)
            for r in good:
                if r[key] == best and (key == "observed_rate" or best > 0):
                    r.setdefault("review", []).append(key)
    return rows


def choose(mask, measured, scale):
    """Central eligible cell. For a void, return the nearest *actual* rim hit."""
    j, i = np.where(mask)
    if not j.size:
        return None
    mid = np.array([np.median(j), np.median(i)])

    def near(cand, center):
        pos = np.column_stack(np.where(cand))
        return pos[np.argmin(np.sum((pos - center) ** 2, axis=1))]

    radius = ndi.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    center = near(mask & (radius == radius.max()), mid)
    if measured[tuple(center)]:
        return (*map(int, center), 0.0)
    if not measured.any():
        return None
    hit = near(measured, center)
    return (*map(int, hit), float(np.linalg.norm(hit - center) * scale))


def masks(valid, lab, ev, h, within, flags, flat):
    measured = valid & (lab != 8)
    return {
        "gap_rim": valid & (lab == 8),
        "unknown_rate": valid & (lab == 0),
        "observed_rate": measured & (ev != 1),
        "tree_rate": valid & (lab == 3),
        "high_m": valid
        & (lab == 1)
        & np.isfinite(h)
        & (h >= within if within is not None else False),
        "foreground": valid & (flags == 2),
        "unrepresented": valid & (flags == 1),
        "flat_jump": measured & flat,
    }


def audit(root, coverage, zones, diag, ov):
    d, g, t, reg, lab, ev = zs.verify(root, coverage)
    z = load_json(zones)
    a = load_json(diag / "trace.json")
    o = load_json(ov / "overlap.json")
    cov = d["coverage"]
    cfg = a["config"]
    if (
        a["bindings"]["coverage"] != cov
        or z["coverage"] != cov
        or a["bindings"]["survey"] != digest(root / "terrain/survey.json")
        or z["bindings"]
        != {
            k: digest(root / k)
            for k in ("terrain/survey.json", "product/manifest.json")
        }
        or a["bindings"]["mesh"] != digest(root / "bound/mesh_manifest.json")
        or a["bindings"]["overlap"] != digest(ov / "overlap.json")
        or o["sha256"] != digest(ov / "support.npz")
        or a["sha256"] != digest(diag / "samples.npz")
        or o["grid"] != g
        or a["cell_m2"] != g["step"] ** 2
        or a["alert_m"] != o["config"]["delta_m"]
        or cfg["tile_m"] != z["config"]["tile_m"]
        or cfg["range_differences_m"][1] != 1
    ):
        raise ValueError("foreign or unbound diagnostic")
    regional = zs.regions(lab, ev, reg, g["step"] ** 2, d["sky_m2"])
    height = t["top"] - t["terrain"]
    tiles = zs.partition(g, reg, lab, ev, height, regional, z["config"])
    if tiles != z["tiles"]:
        raise ValueError("different regional partition")
    rec = tiles["records"]
    rows = join(rec, a["tiles"], a["cell_m2"])
    with np.load(diag / "samples.npz", allow_pickle=False) as f:
        take, m, v = f["take"], f["measured"], f["ranges"][1]
    if not np.array_equal(
        take, trace.sample(g, t["top"], reg, cfg["sight_stride"])[0]
    ) or not np.array_equal(v.sum(axis=1), m):
        raise ValueError("foreign sight samples")
    flags = np.zeros(reg.shape, "u1")
    flags[take] = np.where(m < 3, 1, np.where(v[:, 0].astype("i4") * 2 > m, 2, 3))
    with np.load(ov / "support.npz", allow_pickle=False) as f:
        flat = (
            (f["groups"] > 1)
            & f["transition"]
            & f["flat"]
            & (f["delta"] > a["alert_m"])
        )

    def axis(k):
        return dict(zs.axis(g[k + "0"], g["n" + k], g["step"], cfg["tile_m"])[0])

    ax, ay = axis("x"), axis("y")
    pts = []
    for item, row in zip(rec, rows, strict=True):
        x, y = item["tile"]
        sl = ay[y], ax[x]
        valid = np.isin(reg[sl], zs.REGIONS["outside"])
        seen = flags[sl][valid]
        if (
            np.count_nonzero(seen) != row["sites"]
            or np.count_nonzero(seen >= 2) != row["multiple"]
            or np.count_nonzero(seen == 2) != row["nearer"]
            or np.count_nonzero(flat[sl] & valid) != row["flat_jump"]
        ):
            raise ValueError("counters differ from local grids")
        selected = list(
            dict.fromkeys(
                "gap_rim" if key.startswith("missing_") else key
                for key in row.get("review", [])
            )
        )
        if not selected:
            continue
        q = masks(
            valid, lab[sl], ev[sl], height[sl], row["high_m"], flags[sl], flat[sl]
        )
        for k in selected:
            p = choose(q[k], valid & (lab[sl] != 8), g["step"])
            if p is None:
                row.setdefault("no_surface_target", []).append(k)
                continue
            iy, ix, offset = p
            iy += sl[0].start
            ix += sl[1].start
            if (
                int(t["face"][iy, ix]) < 0
                or not np.isfinite(t["top"][iy, ix])
                or (offset > 0 and k != "gap_rim")
            ):
                raise ValueError("missing target height")
            ident = f"S{len(pts) + 1:02d}"
            xyz = [*xy_of(np.array([iy * g["nx"] + ix]), g)[0], t["top"][iy, ix]]
            pts.append(
                dict(
                    id=ident,
                    block=row["id"],
                    why=k,
                    xyz=list(map(float, xyz)),
                    rim_offset_m=offset,
                    face=int(t["face"][iy, ix]),
                    label=int(lab[iy, ix]),
                    evidence=int(ev[iy, ix]),
                )
            )
            row.setdefault("anchors", []).append(
                dict(id=ident, why=k, rim_offset_m=offset)
            )
    public = dict(
        code=digest(Path(__file__)),
        product=digest(root / "product/manifest.json"),
        zones=digest(zones),
        trace=digest(diag / "trace.json"),
        stride_m=cfg["sight_stride"] * g["step"],
        tile_m=cfg["tile_m"],
        delta_m=a["alert_m"],
        rows=rows,
        note="Ordinal peripheral tiles. Separate extrema in each area stratum including ties. Foreground is the fraction of samples with a strict majority of training depths >1 m closer given at least three usable depths. No projection or surface correctness claim. Gap anchors are real neighboring hits only.",
    )
    return public, pts


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "coverage", "zones", "diag", "overlap", "out"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    public, pts = audit(args.root, args.coverage, args.zones, args.diag, args.overlap)
    args.out.mkdir(parents=True)
    publish(args.out / "summary.json", public)
    publish(
        args.out / "anchors_private.json",
        dict(
            product=public["product"],
            summary=digest(args.out / "summary.json"),
            points=pts,
        ),
    )
    print(len(public["rows"]), "tiles", len(pts), "anchors")
