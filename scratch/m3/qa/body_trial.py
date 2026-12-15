"""Reversible coarse disagreement trial. No writes into any product directory.

All proposals use the frozen training probe. Gate labels and original object
IDs remain unchanged. Additional ID candidates are review links only, even if
all support tests agree. Hold-out records can be inspected only after export.
"""

import argparse
from pathlib import Path
import numpy as np
from scratch.m3.qa import building_appearance as look, body_profiles as profile
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest

NAMES = ("all_tree_votes", "object_supported", "object_abstention")


def majority(counts, category):
    if len(counts) != 5 or any(
        not isinstance(n, (int, np.integer)) or n < 0 for n in counts
    ):
        raise ValueError("invalid appearance group")
    return int(counts[category]) * 2 > sum(map(int, counts))


def decision(row, visible, all_counts, opt):
    if len(row["sections"]) != 3:
        return "no_profile"
    if (
        row["official"]
        and row["height_p98_m"] <= opt["max_tree_height_m"]
        and all(h["observed_wall"] == 0 for h in row["sections"])
        and majority(visible, 3)
        and majority(all_counts, 3)
    ):
        return "canopy_conflict"
    if (
        not row["official"]
        and row["gate"].startswith("reject:roof_fraction<")
        and row["evidence"]
        and all(row["evidence"].values())
        and majority(visible, 1)
        and majority(all_counts, 1)
    ):
        return "building_review"
    return "unchanged"


def variants(labels, ev, votes, conflict):
    if (
        len(labels.shape) != 1
        or any(x.shape != labels.shape for x in (ev, votes, conflict))
        or conflict.dtype != bool
        or np.any(conflict & (labels != 1))
        or np.any((votes >= 0) != (labels == 1))
        or np.any((votes < -1) | (votes > 4))
        or not np.array_equal(ev == 0, labels == 0)
    ):
        raise ValueError("inconsistent building identity")
    for name in NAMES:
        alt = labels.copy()
        evidence = ev.copy()
        chosen = (votes == 3) & (True if name == "all_tree_votes" else conflict)
        alt[chosen] = 3
        evidence[chosen] = 2
        if name == "object_abstention":
            alt[conflict & ~chosen] = 0
            evidence[conflict & ~chosen] = 0
        if not np.array_equal(alt == 0, evidence == 0):
            raise ValueError("label and evidence disagree")
        yield name, alt, evidence


def evaluate(root, coverage, folder, measured, bdir, out):
    if out.exists():
        raise FileExistsError(out)
    zs = look.zs
    d, g, t, reg, _, _ = zs.verify(root, coverage)
    path = root / "product/manifest.json"
    data = profile.bodies.read(root / "bound/mesh_manifest.json", root / "semantic")
    stats = load_json(measured / "summary.json")
    doc = load_json(folder / "profiles.json")
    cat = load_json(bdir / "catalog.json")
    if (
        d["binding"] != data.binding
        or cat["binding"] != d["binding"]
        or stats["sha256"] != digest(measured / "votes.npz")
        or doc["product"] != digest(path)
        or stats["product"] != digest(path)
        or doc["catalog"] != digest(bdir / "catalog.json")
        or cat["sha256"] != digest(bdir / "cores.npz")
        or doc["code"] != digest(Path(profile.__file__))
        or stats["code"] != digest(Path(look.__file__))
        or stats["measure"] != digest(Path(look.patch_vote.__file__))
        or stats["classes"] != ["insufficient", "building", "ground", "tree", "vehicle"]
        or stats["options"] != load_json(root / "patch/vote.json")["options"]
    ):
        raise ValueError("foreign diagnostic")
    with (
        np.load(bdir / "cores.npz", allow_pickle=False) as c,
        np.load(root / "product/faces.npz", allow_pickle=False) as p,
        np.load(measured / "votes.npz", allow_pickle=False) as q,
    ):
        index = c["candidate"]
        labels, ev, owner = p["label_id"], p["evidence_type"], p["building_instance_id"]
        profile.core.membership(cat["candidates"], labels, index, owner)
        ids, v = q["faces"], q["classes"]
        if (
            not np.array_equal(ids, np.flatnonzero(labels == 1))
            or not np.array_equal(look.feature_vote(q, stats["options"]), v)
            or stats["counts"] != np.bincount(v, minlength=5).tolist()
        ):
            raise ValueError("missing building observations")
    votes = np.full(len(labels), -1, "i1")
    votes[ids] = v
    nz = profile.bodies.geometry(data)[2]
    face = t["face"]
    tc = np.where(face >= 0, index[face], 0)
    histogram = np.bincount(
        5 * index[ids].astype(int) + v, minlength=5 * (len(cat["candidates"]) + 1)
    ).reshape(-1, 5)
    rows = []
    for row, y in zip(doc["profiles"], cat["candidates"], strict=True):
        c = row["core"]
        if (
            y["core"] != c
            or y["building"] != row["official"]
            or y["gate"] != row["gate"]
            or profile.support(row, doc["config"]) != row["evidence"]
        ):
            raise ValueError("mismatched gate evidence")
        j, i = np.where(tc == c)
        f = face[j, i]
        z0, _, z1 = y["z_p02_p50_p98_m"]
        use = (t["top"][j, i] >= (z0 + z1) / 2) & (nz[f] > doc["config"]["roof_abs_nz"])
        upper = f[use]
        if len(upper) * g["step"] ** 2 != row["upper_top_m2"] or y["faces"] != int(
            histogram[c].sum()
        ):
            raise ValueError("missing roof area")
        visible = np.bincount(votes[upper], minlength=5).tolist()
        hits = histogram[c].tolist()
        state = decision(row, visible, hits, stats["options"])
        rows.append(
            dict(
                core=c,
                official=row["official"],
                all_faces=hits,
                upper_top_cells=visible,
                trial=state,
            )
        )
    flagged = [r["core"] for r in rows if r["trial"] == "canopy_conflict"]
    review = [r["core"] for r in rows if r["trial"] == "building_review"]
    conflict = np.isin(index, flagged)
    trace = np.isin(index, review)
    if (
        (conflict & trace).any()
        or (owner[conflict] == 0).any()
        or (owner[trace] != 0).any()
    ):
        raise ValueError("altered original assignments")
    changes = {}
    for name, alt, ev2 in variants(labels, ev, votes, conflict):
        change = alt != labels
        top_label, top_ev = zs.raster(face, alt, ev2)
        zones = {}
        for key in ("E", "EC", "outside"):
            area = np.isin(reg, zs.REGIONS[key])
            z = zs.count(top_label[area], top_ev[area], g["step"] ** 2)
            if z["missing"] != d["sky_m2"][key]["missing"]:
                raise ValueError("gap changed")
            zones[key] = {k: z[k] for k in (*zs.KEYS, "classes")}
        changes[name] = dict(
            changed=int(change.sum()),
            tree=int(np.sum(alt[change] == 3)),
            unknown=int(np.sum(alt[change] == 0)),
            previously_observed=int((ev[change] == 1).sum()),
            zones=zones,
        )
    out.mkdir(parents=True)
    dest = out / "trial.npz"
    ids = np.flatnonzero((votes == 3) | conflict | trace)
    np.savez_compressed(
        dest,
        ids=ids,
        votes=votes[ids],
        core=index[ids],
        official=owner[ids],
        conflict=conflict[ids],
        review=trace[ids],
    )
    with np.load(dest, allow_pickle=False) as pack:
        if not np.array_equal(pack["ids"], ids) or any(
            not np.array_equal(pack[k], v0[ids])
            for k, v0 in (
                ("votes", votes),
                ("core", index),
                ("official", owner),
                ("conflict", conflict),
                ("review", trace),
            )
        ):
            raise ValueError("bad review manifest")
    report = dict(
        product=digest(path),
        measured=digest(measured / "summary.json"),
        profile=digest(folder / "profiles.json"),
        code=digest(Path(__file__)),
        sha256=digest(dest),
        flagged=flagged,
        review=review,
        rows=rows,
        without_core=histogram[0].tolist(),
        changes=changes,
        note="Exploratory, not new acceptance criteria. Majority uses all faces or projected upper roof cells, including those with insufficient evidence. Cases are not automatically approved or deleted. Only proxy class labels and evidence are compared. No edits to face IDs, geometry, official ownership, RF materials or base products.",
    )
    publish(out / "trial.json", report)
    print(flagged, review, [(k, r["changed"]) for k, r in changes.items()])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "coverage", "folder", "measured", "bdir", "out"):
        p.add_argument(k, type=Path)
    evaluate(**vars(p.parse_args()))
