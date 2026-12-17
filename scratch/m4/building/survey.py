"""Extract a registered building plus context and propose exact seam repairs only.

A boundary of a semantic object is usually shared with another semantic
object. Only edges open in the entire parent mesh may be paired. Neighbour
stars, face order, evidence, and original vertex IDs are kept for review.
"""

import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np

from scratch.m3.refine.terrain_grid import load_survey, locations
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest
from scratch.m4.holdout import load_scene


def order(catalog, radio=True, *, editable=False):
    """A global material control is a prior for inspection, not causal attribution."""
    result = []
    for item in catalog["candidates"]:
        accepted = item["gate"] == "accepted" and bool(item["building"])
        candidate = (not item["building"] and item.get("core", 0) > 0
                     and item["gate"].startswith("reject:"))
        if not accepted and (editable or not candidate):
            continue
        links = [r for r in item["radio"] if r["complete"]]
        sensitive = sum(bool(r["glass_sensitive"]) for r in links)
        if radio and not sensitive:
            continue
        key = int(item["building"] if accepted else item["core"])
        priority = (-sensitive, -len(links), -item["wall_m2"], not accepted, key)
        result.append((priority, item))
    return [x for _, x in sorted(result, key=lambda a: a[0])]


def edges(f, body):
    e = np.stack((f, np.roll(f, -1, axis=1)), axis=-1).reshape(-1, 2)
    unique, back, count = np.unique(
        np.sort(e, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    back = back.ravel()
    inside = np.bincount(back, weights=np.repeat(body, 3)) > 0
    signed = np.bincount(back, weights=np.where(e[:, 0] < e[:, 1], 1, -1))
    selection = (count[back] == 1) & inside[back]
    return dict(
        open=int((inside & (count == 1)).sum()),
        nonmanifold=int((inside & (count > 2)).sum()),
        winding=int((inside & (count == 2) & (signed != 0)).sum()),
        shared=int(
            ((count == 2) & (np.bincount(back, weights=np.repeat(body, 3)) == 1)).sum()
        ),
    ), e[selection]


def cycle(faces, idx):
    """A welded interior vertex needs one connected cycle in its link."""
    group = faces[(faces == idx).any(1)]
    if len(group) < 3 or (group == idx).sum() != len(group):
        return False
    ring = group[group != idx].reshape(-1, 2)
    links = defaultdict(set)
    for a, b in ring:
        if a == b or b in links[a]:
            return False
        links[a].add(b)
        links[b].add(a)
    if any(len(neighbors) != 2 for neighbors in links.values()):
        return False
    reached = set()
    stack = [next(iter(links))]
    while stack:
        i = stack.pop()
        if i not in reached:
            reached.add(i)
            stack.extend(links[i] - reached)
    return len(reached) == len(links)


def seam_plan(v, f, body):
    before, opening = edges(f, body)
    mapping = np.arange(len(v))
    checks = []
    if not len(opening):
        return mapping, before, before, checks
    ends = np.unique(opening)
    _, inv = np.unique(v[ends], axis=0, return_inverse=True)
    group = np.full(len(v), -1, int)
    group[ends] = inv.ravel()
    candidates = defaultdict(list)
    for e in opening:
        candidates[tuple(sorted(group[e]))].append(e)
    match = defaultdict(set)
    for es in candidates.values():
        if len(es) == 2 and np.array_equal(group[es[0]], group[es[1][::-1]]):
            for i, j in zip(es[0], es[1][::-1], strict=True):
                if i != j:
                    match[tuple(sorted((int(i), int(j))))].add(
                        tuple(sorted(group[es[0]]))
                    )
    after = before
    for (a, b), e in sorted(match.items()):
        if (
            len(e) != 2
            or (group[ends] == group[a]).sum() != 2
            or not np.array_equal(v[a], v[b])
        ):
            continue
        trial = mapping.copy()
        trial[b] = a
        moved = trial[f]
        incident = moved[(moved == a).any(1)]
        if not cycle(incident, a):
            continue
        neighbors = np.unique(incident)
        if any(not cycle(moved, n) for n in neighbors if n != a):
            continue
        state, _ = edges(moved, body)
        if (
            state["open"] >= after["open"]
            or state["winding"] > after["winding"]
            or state["nonmanifold"] > after["nonmanifold"]
        ):
            continue
        mapping = trial
        after = state
        checks.append(dict(keep=a, drop=b, closed=before["open"] - state["open"]))
    if not np.array_equal(v[mapping], v):
        raise ValueError("coordinate drift")
    return mapping, before, after, checks


def axes(xyz):
    normal = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    area = 0.5 * np.linalg.norm(normal, axis=1)
    if not np.isfinite(area).all() or (area <= 1.0e-12).any():
        raise ValueError("bad face area")
    n = normal / (2 * area[:, None])
    u = n[:, 0] + 1j * n[:, 1]
    # Orthogonal facade family, invariant to signed normals and 90-degree rotations.
    s = (area * u**4).sum()
    phi = np.angle(s) * 0.25
    c, t = np.cos(phi), np.sin(phi)
    return np.array([[c, t, 0], [-t, c, 0], [0, 0, 1.0]]), float(abs(s) / area.sum())


def frame(v, f, inside):
    rot, quality = axes(v[f[inside]].astype(float))
    uvw = v[np.unique(f[inside])] @ rot.T
    lo, hi = uvw.min(0), uvw.max(0)
    return dict(
        rotation=rot.tolist(), min=lo.tolist(), max=hi.tolist(), strength=quality
    )


def select(b, catalog, mode, index, prior):
    # The survey command can propose seam repairs; its index is always in
    # the official-only namespace, never in the broader inspection queue.
    choices = order(catalog, mode != "control", editable=True)
    if not choices:
        raise ValueError("no qualifying building for requested experiment")
    if mode == "match":
        if not prior:
            raise ValueError("missing pilot location")
        ref = load_json(prior)["building"]
        dist = np.array(
            [np.linalg.norm(np.array(t["mean_xyz"]) - ref["mean_xyz"]) for t in choices]
        )
        good = [
            q
            for q, x in enumerate(choices)
            if dist[q] < 0.25 * ref["height_p98_m"]
            and abs(x["height_p98_m"] / ref["height_p98_m"] - 1) < 0.12
        ]
        if len(good) != 1:
            raise ValueError("no unique height and location correspondence")
        index = good[0]
    if not 0 <= index < len(choices):
        raise ValueError("index outside qualified buildings")
    chosen = choices[index]
    if (
        not np.sum(b.data["building_instance_id"] == chosen["building"])
        == chosen["faces"]
    ):
        raise ValueError("catalog face mismatch")
    return chosen


def support(b, g, t, fids, body):
    xyz = b.v[b.f[fids]].mean(1)
    y, x, ok = locations(xyz[:, :2], g)
    dz = np.where(ok, xyz[:, 2] - t["terrain"][y, x], np.nan)
    near = np.isfinite(dz) & (abs(dz) <= g["step"])
    around = (
        (~body)
        & near
        & (b.data["evidence_type"][fids] == 1)
        & np.isin(b.data["label_id"][fids], [2, 4, 5])
    )

    def keys(selected):
        tri = b.f[fids[selected]].astype(np.int64)
        u = np.minimum(tri, np.roll(tri, 1, axis=1))
        v = np.maximum(tri, np.roll(tri, 1, axis=1))
        return (u * len(b.v) + v).ravel()

    tied = np.intersect1d(keys(body & near), keys(around))
    return dict(
        lower_body_faces=int((near & body).sum()),
        nearby_measured_ground=int(around.sum()),
        shared_ground_edges=int(len(tied)),
        minimum_height_m=float(np.nanmin(dz[body]))
        if np.isfinite(dz[body]).any()
        else None,
    )


def check_membership(chosen, owner, work, quarantine):
    key = chosen["building"]
    if (not key or chosen["core"] in quarantine or owner.shape != work.shape
            or int((owner == key).sum()) != chosen["faces"]
            or not np.array_equal(owner == key, work == key)):
        raise ValueError("quarantined or unbound working identity")


def _check_reviews(report, p0, trial, chosen):
    from scratch.m3.qa import body_trial, surface_contract

    complete = p0 / "complete.json"
    if not complete.is_file() or not trial.is_file():
        raise ValueError("missing P0 complete.json or trial.json")
    p0_hash = digest(complete)
    if report.get("p0") != p0_hash or report.get("trial") != digest(trial):
        raise ValueError("stale intake: P0 or trial changed")
    surface, current = load_json(complete), load_json(trial)
    if (surface.get("product") != report["product"]
            or current.get("product") != report["product"]
            or surface.get("catalog") != report["catalog"]
            or surface.get("code") != digest(Path(surface_contract.__file__))
            or current.get("code") != digest(Path(body_trial.__file__))
            or not current.get("profile")
            or current["profile"] != surface.get("inputs", {}).get("profiles")):
        raise ValueError("foreign P0 or trial evidence")

    core = chosen["core"]
    rows = [r for r in current.get("rows", []) if r["core"] == core]
    if (current.get("flagged") != report["quarantine"]
            or current.get("review") != report["provisional"]
            or core in current["flagged"] or core in current["review"]
            or len(rows) != 1 or rows[0]["official"] != chosen["building"]
            or rows[0]["trial"] != "unchanged"):
        raise ValueError("conflicting trial or quarantine")
    for name in ("ground.npz", "faces.npz"):
        path = p0 / name
        if not path.is_file() or surface.get("outputs", {}).get(name) != digest(path):
            raise ValueError("missing or changed P0 evidence: " + name)
    return p0_hash


def guard(entry, intake, root, catalog, chosen, owner, *, p0=None, trial=None):
    """This command proposes only exact seam joins; never approve novel geometry."""
    if intake is None:
        if entry.get("provenance", {}).get("region") in ("L1", "L2"):
            return None
        raise ValueError("full-scene survey requires --intake")
    if p0 is None or trial is None:
        raise ValueError("survey with intake requires --p0 and --trial")
    from scratch.m4.building import intake as source

    report = load_json(intake / "complete.json")
    path = intake / "identities.npz"
    if (report["product"] != digest(root / "product/manifest.json")
            or report["catalog"] != digest(catalog / "catalog.json")
            or report["survey_code"] != digest(Path(__file__))
            or report["code"] != digest(Path(source.__file__))
            or report["outputs"][path.name] != digest(path)):
        raise ValueError("stale intake")
    p0_hash = _check_reviews(report, p0, trial, chosen)
    with np.load(path) as layers:
        check_membership(chosen, owner, layers["working_official"], report["quarantine"])
    jobs = [j for j in report["jobs"] if j["core"] == chosen["core"]]
    if (len(jobs) != 1 or jobs[0]["official"] != chosen["building"]
            or jobs[0]["role"] != "unchanged" or jobs[0]["automatic_edit"]):
        raise ValueError("conflicting work order")
    return dict(receipt=digest(intake / "complete.json"), p0=p0_hash,
                restrictions=jobs[0]["review"], automatic_edit=False)


def run(root, catalog, out, mode="radio", index=0, prior=None, intake=None, *,
        p0=None, trial=None):
    b, variants = load_scene(root)
    info = load_json(catalog / "catalog.json")
    if (
        info["binding"] != b.binding
        or digest(catalog / "cores.npz") != info["sha256"]
        or (mode != "control" and info["rays"] != digest(root / "rays2.json"))
    ):
        raise ValueError("wrong building catalog or development links")
    chosen = select(b, info, mode, index, prior)
    receipt = guard(b.entry, intake, root, catalog, chosen, b.data["building_instance_id"],
                    p0=p0, trial=trial)
    region = b.data["building_instance_id"] == chosen["building"]
    verts = np.unique(b.f[region])
    fids = np.flatnonzero(np.isin(b.f, verts).any(1))
    vids, f = np.unique(b.f[fids].ravel(), return_inverse=True)
    f = f.reshape(-1, 3)
    body = region[fids]
    v = b.v[vids].astype("f")
    if not np.array_equal(v, b.v[vids]) or not np.array_equal(vids[f], b.f[fids]):
        raise ValueError("context extraction drift")
    mapping, before, after, changes = seam_plan(v, f, body)
    frame_info = frame(v, f, body)
    g, t = load_survey(root / "terrain", b)
    footing = support(b, g, t, fids, body)
    lab, ev = variants["product"]
    with np.load(root / "product/faces.npz") as a:
        facade = a["rf_layer"][fids] == load_json(root / "product/manifest.json")[
            "rf_layers"
        ].index("facade")
    if np.any(lab[fids[body]] != 1):
        raise ValueError("non-building owner")
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        out / "source.npz",
        v=v,
        f=f.astype("i4"),
        fid=fids,
        vid=vids,
        body=body,
        label=lab[fids],
        evidence=ev[fids],
        facade=facade,
        mapping=mapping.astype("i4"),
    )
    result = dict(
        mode=mode,
        position=index,
        building=chosen,
        intake=receipt,
        frame=frame_info,
        before=before,
        after=after,
        changes=changes,
        footing=footing,
        body_faces=int(body.sum()),
        local_faces=len(body),
        code=digest(Path(__file__)),
        catalog=digest(catalog / "catalog.json"),
        binding=b.binding,
        source=digest(out / "source.npz"),
        product=digest(root / "product/manifest.json"),
        prior=digest(prior) if prior else None,
        note="Opened seams require exact coordinates and intact vertex stars. Shared boundaries with a neighbour are not holes. RF priority reflects a global control, not a per-building conclusion.",
    )
    publish(out / "survey.json", result)
    print(
        "body",
        chosen["building"],
        "support",
        footing,
        "state",
        before,
        after,
        "joins",
        changes[:5],
        flush=True,
    )


def load(root, folder, b):
    data = load_json(folder / "survey.json")
    if (
        data["code"] != digest(Path(__file__))
        or data["binding"] != b.binding
        or data["product"] != digest(root / "product/manifest.json")
        or data["source"] != digest(folder / "source.npz")
    ):
        raise ValueError("changed building pack")
    with np.load(folder / "source.npz") as a:
        z = dict(a)
    if not np.array_equal(b.v[z["vid"]], z["v"]) or not np.array_equal(
        z["vid"][z["f"]], b.f[z["fid"]]
    ):
        raise ValueError("source correspondence failed")
    return data, z


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ["root", "catalog", "out"]:
        p.add_argument(arg, type=Path)
    p.add_argument("--mode", choices=["radio", "match", "control"], default="radio")
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--prior", type=Path)
    p.add_argument("--intake", type=Path)
    p.add_argument("--p0", type=Path, help="Current surface directory containing complete.json")
    p.add_argument("--trial", type=Path, help="Current candidate review trial.json file")
    run(**vars(p.parse_args()))
