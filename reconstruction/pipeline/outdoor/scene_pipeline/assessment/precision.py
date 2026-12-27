"""Archive precision patch and evidence rules, limited to the LoD2.2 elements."""

import numpy as np
import shapely as sh

from ..candidates.topology import need, normal, regular_groups
from .quality import f32, require_candidate


def patch_sets(q):
    v, f = q["v"], q["f"]
    g = np.asarray(q["groups"])
    names = {int(k): v for k, v in q["meta"]["group_names"].items()}
    spec = q["meta"].get("fit", {})
    norm = normal(v, f)
    norm = norm / np.linalg.norm(norm, axis=1, keepdims=True)
    roof = norm[:, 2] > 0.12
    wall = abs(norm[:, 2]) <= 0.12
    inds = np.empty(len(f), object)
    need(g.shape == (len(f),) and set(np.unique(g)) <= set(names), "missing patch labels")
    for i, name in names.items():
        inds[g == i] = name
    if spec.get("kind", "").startswith("repeat-cylinder"):
        center = v[f].mean(1)
        s, t = (center[:, :2] @ spec["rotation"] - spec["origin"]).T
        bin0 = np.searchsorted(spec["stations"], t)
        for i in np.unique(bin0[roof]):
            inds[roof & (bin0 == i)] = f"roof_vault_{i:04d}"
        for j, cap in enumerate(spec.get("edge_caps", [])):
            dist = s if not j else spec["width"] - s
            level = cap["h"] + cap["k"] * np.maximum(dist - cap["u"], 0.0)
            m = roof & (abs(center[:, 2] - level) < 0.0003)
            inds[m & (dist <= cap["u"])] = f"roof_parapet_{j:d}"
            inds[m & (dist > cap["u"])] = f"roof_parapet_return_{j:d}"
    for j, step in enumerate(spec.get("interventions", [])):
        center = v[f].mean(1)
        if step["kind"] == "parapet":
            area = sh.from_geojson(step["inset"])
            lid = (
                roof
                & sh.contains_xy(area, *center[:, :2].T)
                & (abs(center[:, 2] - step["lower"]) < 0.001)
            )
            inds[lid] = f"roof_recess_{j:03d}"
            ii = (
                roof
                & (abs(center[:, 2] - step["top"]) < 0.001)
                & sh.dwithin(sh.points(center[:, :2]), area, step["offset_m"] * 1.8)
            )
            inds[ii] = f"roof_parapet_{j:03d}"
        elif step["kind"] == "roof_house":
            area = sh.from_geojson(step["extent"])
            ii = (
                roof
                & sh.contains_xy(area, *center[:, :2].T)
                & (abs(center[:, 2] - step["top"]) < 0.001)
            )
            inds[ii] = f"roof_house_{j:03d}"
    # Refine wall groups using true angular changes, keeping coplanar runs joined.
    gw, _nw, _ = regular_groups(v, f, 0.05)
    for i in np.unique(gw[wall]):
        inds[wall & (gw == i)] = f"wall_{i:04d}"
    if spec.get("frozen_lower_components"):
        for i in np.unique(gw[wall]):
            j = wall & (gw == i)
            xyz = v[f[j]].reshape(-1, 3)
            if (
                xyz[:, 2].max() < spec["retain_below_m"]
                and np.ptp(xyz[:, 2]) > 1
                and np.ptp(xyz[:, :2], axis=0).max() < 0.25
            ):
                inds[j] = f"pillar_or_wall_{i:04d}"
    require_candidate(
        roof.any() and all(name.startswith("roof") for name in inds[roof]), "unassigned roof patch"
    )
    names, inv = np.unique(inds, return_inverse=True)
    return inv.reshape(-1) + 1, {int(i + 1): str(a) for i, a in enumerate(names)}


def coherent(q, apply=False):
    v, f = q["v"], q["f"]
    ids, names = patch_sets(q)
    n = normal(v, f)
    area = np.linalg.norm(n, axis=1) * 0.5
    sets = []
    summary = {}
    for gid, name in names.items():
        m = ids == gid
        role = (
            "roof"
            if name.startswith(("roof",))
            else "wall"
            if name.startswith(("wall", "pillar"))
            else "base"
        )
        if role == "base":
            continue
        # Independent of triangulation density, even disconnected fragments of an analytic chord share a plane.
        x = v[np.unique(f[m])]
        err = []
        for X in (x, f32(x)):
            y = X - X.mean(0)
            a = np.linalg.svd(y, full_matrices=False)[2][-1]
            err.append(float(abs(y @ a).max()))
        sets.append(
            {
                "id": gid,
                "name": name,
                "role": role,
                "area": area[m].sum(),
                "n": len(x),
                "faces": int(m.sum()),
                "error": err[0],
                "fp32": err[1],
                "mm": max(err) * 1000,
            }
        )
    for role in ("roof", "wall"):
        a = [i for i in sets if i["role"] == role]
        single = [x for x in a if x["faces"] == 1]
        summary[role] = {
            "groups": len(a),
            "total_area": sum(x["area"] for x in a),
            "single_area": sum(x["area"] for x in single),
            "single": len(single),
            "max_deviation_m": max([x["error"] for x in a] or [0.0]),
            "max_float32_m": max([x["fp32"] for x in a] or [0.0]),
            "violations": sum(x["mm"] > 1.0 for x in a),
            "worst": sorted(a, key=lambda r: -r["mm"])[:3],
        }
    if apply:
        q["groups"] = ids
        q["meta"]["group_names"] = names
        q["meta"]["group_counts"] = {
            k: sum(x.startswith(group) for x in names.values())
            for k, group in [("roof", ("roof",)), ("wall", ("wall", "pillar")), ("base", ("base",))]
        }
    return summary, sets


def proven_faces(q, c, ids, Q, d):
    n = normal(q["v"], q["f"])
    norm = n / np.linalg.norm(n, axis=1, keepdims=True)
    m = (
        (c["masks"]["wall"] | c["masks"]["roof"])
        & (d < 0.23)
        & ((abs((norm[ids] * c["N"]).sum(1))) > 0.84)
        & (norm[ids, 2] > -0.12)
    )
    a = np.bincount(ids[m], minlength=len(n))
    need(len(a) == len(n), "nearest face")
    # Require distributed support along the face. A single near hit cannot promote an entire blind extension.
    tri = q["v"][q["f"]]
    area = np.linalg.norm(n, axis=1) / 2
    centers = tri.mean(1)
    sides = np.linalg.norm(tri - centers[:, None, :], axis=2)
    close = np.zeros(len(n), "i4")
    if m.any():
        for j in range(3):
            ix = ids[m]
            target = 0.63 * tri[ix, j] + 0.37 * centers[ix]
            within = np.linalg.norm(Q[m] - target, axis=1) < np.maximum(0.48, sides[ix, j] * 0.40)
            close += np.bincount(ix[within], minlength=len(n)) > 0
    observed = (a >= np.maximum(3, np.ceil(area * 0.25))) & (close == 3)
    prior = np.asarray(q.get("evidence", np.full(len(n), "inferred")))
    need(prior.shape == (len(n),), "face evidence count")
    weak = np.isin(prior, ["placeholder", "unknown"])
    observed &= ~weak
    q["evidence"] = np.where(weak, prior, np.where(observed, "observed", "inferred"))
    report = {
        "observed": int(observed.sum()),
        "inferred": int((~observed & ~weak).sum()),
        "unknown": int((prior == "unknown").sum()),
        "placeholder": int((prior == "placeholder").sum()),
        "observed_m2": area[observed].sum(),
        "all_m2": area.sum(),
        "policy": ">=3 nearby fused voxel supports spanning 3 face sectors, each confirmed in two model views, angle >=8 degrees. Placeholder and unknown labels remain unchanged.",
    }
    q["meta"]["surface_support"] = report
    return report


def compare_panels(context, spec):
    """Assess more.alternative against the original roof once, before any contact union."""
    if "baseline_planes" not in context:
        q = context["q"]
        # Outdoor's broad roof label can span multiple pitched planes.
        groups, names, _ = regular_groups(q["v"], q["f"])
        source = dict(q, groups=groups, meta=dict(q["meta"], group_names=names))
        context["baseline_planes"] = coherent(source)[0]["roof"]
    prior = context["baseline_planes"]
    if prior["violations"] and spec["panels"] < prior["groups"] / 3:
        spec.update(
            resolved_rough_surface=True,
            supported_analytic_plane_n=len(spec["planes"]),
            source_rough_violations=prior["violations"],
            source_groups=prior["groups"],
        )
