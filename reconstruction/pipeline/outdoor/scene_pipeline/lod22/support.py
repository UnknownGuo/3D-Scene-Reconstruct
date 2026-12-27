"""Bind historical decisions to their current support rechecks. No receipt is modified."""

from pathlib import Path
from coreio import load, require as req, sha


def witness(site, book, now):
    req(book["site"] == site and book["terrain_sha"] == now, "live terrain binding")
    if "original_terrain_sha" not in book:
        req(not ({"terrain_recheck", "terrain_recheck_sha"} & set(book)), "partial terrain record")
        return None
    p = Path(book["terrain_recheck"])
    req(sha(p) == book["terrain_recheck_sha"], "untrusted terrain replay")
    w = load(p)
    req(
        w["site"] == site
        and (w["old_terrain"], w["new_terrain"]) == (book["original_terrain_sha"], now),
        "terrain replay version",
    )
    expected = {x["id"] for x in book["objects"]}
    req(
        len(w["objects"]) == len(expected) == book["n"]
        and {x["id"] for x in w["objects"]} == expected,
        "rechecked objects",
    )
    req(
        w["min_distance"] > 0 and not w["adjacency"]["intersections"] and w["changed_area_m2"] > 0,
        "replayed occupancy",
    )
    for x in w["objects"]:
        req(
            x["unchanged"]
            and x["precision"] == "32+64"
            and x["distance_to_changed_cells"] > 0
            and x["closure"]["worst"] <= 0.001,
            "terrain contact",
        )
    return w


def current(site, source, book, base, now):
    req(source["site"] == site and book["site"] == site, "decision site")
    prior = witness(site, base, now)
    update = witness(site, book, now)
    if update is None:
        req(source["terrain_sha"] == now, "missing terrain recheck")
        return source
    req(
        prior is not None
        and prior["old_terrain"] == source["terrain_sha"] == update["old_terrain"],
        "prior terrain identity",
    )
    req(
        prior["changed_area_m2"] == update["changed_area_m2"]
        and prior["adjacency"]["n"] == update["adjacency"]["n"] == base["n"],
        "incomplete neighborhood replay",
    )
    by = {r["id"]: r for r in update["eligibility"]}
    req(
        len(by) == len(update["eligibility"]) == len(source["decisions"]),
        "missing eligibility replay",
    )
    for d in source["decisions"]:
        w = by[d["id"]]
        req(
            w["point_masks_equal"] and w["replace"] == d["replace"] and w["mode"] == d.get("mode"),
            "different domains or decision",
        )
        req(sha(d["review"]) == d["review_sha"], "review binding")
        review = load(d["review"])
        expected = [
            (
                x["mode"],
                x["eligible"],
                x["reasons"],
                x["foot"]["added_ground"]["road"],
                x["foot"]["added_ground"]["wet"],
            )
            for x in review["trials"]
            if x["generated"]
        ]
        req(
            [x[:3] for x in expected]
            == [(x["mode"], x["eligible"], x["reasons"]) for x in d["trials"] if x["generated"]],
            "candidate identity",
        )
        got = [(x["mode"], x["eligible"], x["reasons"], x["road"], x["wet"]) for x in w["checks"]]
        req(expected == got, ("altered candidate replay", site, d["id"]))
    return dict(
        source,
        source_terrain_sha=source["terrain_sha"],
        terrain_sha=update["new_terrain"],
        recheck_sha=book["terrain_recheck_sha"],
    )
