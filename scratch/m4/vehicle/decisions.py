"""Bind a vision-agent card reading to a measured pose and recheck the requested direction."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest
from scratch.m4.vehicle import (
    envelope as ev,
    fit_library as fit,
    library,
    tracks,
    review_cards,
)

TYPES = ("sedan", "suv", "mpv", "van", "flatbed", "pickup", "box_truck", "bus")


def read_opinions(m, alt):
    fp = m / "cards/index.json"
    cards = load_json(fp)
    label = load_json(m / "vision_read.json")
    if (
        label["split"] != "train"
        or cards["split"] != "train"
        or label["cards"] != digest(fp)
        or cards["code"] != digest(Path(review_cards.__file__))
        or cards["alternatives"] != digest(m / "aligned/alternatives.json")
    ):
        raise ValueError("unbound sample sheet")
    for name, h in cards["pages"].items():
        if Path(name).name != name or digest(fp.parent / name) != h:
            raise ValueError("altered review cards")
    ids = [
        r["track"]
        for r in alt["objects"]
        if any(not v["reasons"] for v in r["matches"].values())
    ]
    if (
        len(set(ids)) != len(ids)
        or ids != [q["track"] for q in cards["objects"]]
        or ids != [q["track"] for q in label["objects"]]
    ):
        raise ValueError("missing or repeated decisions")
    for record, q in zip(cards["objects"], label["objects"]):
        if (
            q["body"] not in (*TYPES, "?")
            or q["front"] not in ("L", "R", "?")
            or not q["cue"]
            or len({v["gi"] for v in record["views"]}) < 2
            or any(v["gi"] % 5 == 0 for v in record["views"])
        ):
            raise ValueError("invalid evidence")
    return {q["track"]: q for q in label["objects"]}


def decide(opinion, alternatives):
    if not opinion:
        return "no_geometry", None
    key = opinion["body"]
    if key == "?" or opinion["front"] == "?":
        return "review_uncertain", None
    old = alternatives.get(key)
    if not old or old["reasons"]:
        return "incompatible_geometry", None
    side = int(opinion["front"] == "L")
    if old["heading"]["resolved"] and old["heading"]["best"] != side:
        return "front_conflict", None
    return "check", side


def refit(record, a, cams, masks, t, k, opt):
    plane = record["plane"]
    p = np.array(record["p"])
    used = record["used"]
    views = t["views"]
    obs = [ev.observation(views[i], cams[views[i]["gi"]]) for i in used]
    spec = ev.polar(obs, np.array(record["base"]), opt["hull_directions"])
    d = a["dims"]
    hull = a["v"][ConvexHull(a["v"]).vertices]
    limits = fit.scale_interval(p, d, record["height_hint"], opt)
    x, dist, ok = fit.align(p, plane, d, hull, spec, limits, k, opt)
    mat = fit.similarity(x, plane)
    err = fit.check_pose(a, plane, mat)
    v = fit.world(a["v"], mat)
    poly = fit.world(hull, mat)
    checks = []
    for j in used + record["check"]:
        row = views[j]
        cam = cams[row["gi"]]
        uv, inside = fit.project(v, cam)
        q = fit.raster(uv, a["f"], masks[j]) if inside.all() else 0.0
        checks.append(dict(view=j, gi=cam[0], hull=ev.validate(poly, cam, row), iou=q))
    fit_mid = float(np.median([z["iou"] for z in checks[: len(used)]]))
    group = checks[len(used) :]
    held = [z["iou"] for z in group]
    fail = []
    if not ok or fit_mid < opt["fit_iou"]:
        fail.append("pose_fit")
    if np.median(held) < opt["internal_iou"] or min(held) < opt["min_individual"]:
        fail.append("pose_check")
    if (
        np.median([z["hull"] for z in group])
        < record["check_iou"] - opt["delta_fit_hull"]
    ):
        fail.append("hull_regression")
    size = d * x[3]
    return dict(
        matrix=mat.tolist(),
        scale=float(x[3]),
        base=mat[:3, 3].tolist(),
        dimensions=size.tolist(),
        yaw_deg=float(np.degrees(x[2]) % 360),
        front_axis=k,
        wheel_error_m=err,
        footprint=ev.area(np.r_[x[:3], size], plane).tolist(),
        fit_iou=fit_mid,
        check_iou=float(np.median(held)),
        support_mae_m=float(dist.mean()),
        marks=checks,
        reasons=fail,
    )


def run(root, table, kit, out):
    m = root / "vehicle"
    names = [
        "tracks.json",
        "crops/plan.json",
        "aligned/alternatives.json",
        "dims/fits.json",
        "auto/proposal.json",
        "cards/index.json",
        "vision_read.json",
    ]
    files = {k: digest(m / k) for k in names}
    track, alt, fitset, proposer = [
        load_json(m / k) for k in [names[i] for i in [0, 2, 3, 4]]
    ]
    cams, poses, seg = tracks.table_for(root, table)
    assets = library.read(kit)
    if (
        alt["fits"] != files[names[3]]
        or alt["library"] != digest(kit / "library.json")
        or alt["code"] != digest(Path(fit.__file__))
        or fitset["tracks"] != files["tracks.json"]
        or fitset["plan"] != files[names[1]]
        or track["poses"] != poses
        or track["table"] != digest(table)
        or track["binding"]["frame_index"] != digest(seg / "index.json")
        or any(
            files[k] != h for k, h in proposer["scene"]["files"].items() if k in files
        )
    ):
        raise ValueError("unbound shape alternatives")
    opinions = read_opinions(m, alt)
    checks = fit.mask_cache(cams, seg, track, fitset["objects"])
    items = []
    for entry, rec, prior in zip(
        alt["objects"], fitset["objects"], proposer["objects"], strict=True
    ):
        j = entry["track"]
        if not j == rec["track"] == prior["track"] == len(items) + 1:
            raise ValueError("shuffled track")
        item = dict(
            track=j,
            fit=rec["fit"],
            check=rec["check"],
            footing=rec["plane"],
            pose_jitter=rec.get("jitter"),
            automatic=prior["proposal"],
            appearance=opinions.get(j),
            fit_iou=0.0,
        )
        items.append(item)
        status, orient = decide(item["appearance"], entry["matches"])
        if status != "check":
            item["reasons"] = [status]
            continue
        key = opinions[j]["body"]
        item.update(
            refit(rec, assets[key], cams, checks, track, orient, alt["options"])
        )
        item["body"] = key
        item["origin"] = (
            "agent_agrees"
            if key == prior["proposal"]
            else ("agent_veto" if prior["proposal"] else "agent_resolves")
        )
    kept = ev.collisions(items, alt["options"]["overlap_m2"])
    summary = dict(
        tracks=len(items),
        read=len(opinions),
        accepted=len(kept),
        types=dict(Counter(x["body"] for x in kept)),
        resolution=dict(Counter(x["origin"] for x in kept)),
        reasons=dict(Counter(k for x in items for k in x["reasons"])),
        fit_median_iou=float(np.median([v["fit_iou"] for v in kept])) if kept else None,
        held_median_iou=float(np.median([v["check_iou"] for v in kept]))
        if kept
        else None,
    )
    out.mkdir(exist_ok=False, parents=True)
    publish(
        out / "decisions.json",
        dict(
            code=digest(Path(__file__)),
            files=files,
            library=alt["library"],
            summary=summary,
            objects=items,
            note="Agent decisions from training photos only. No automated acceptance on type similarity alone. No changes to observed geometry.",
        ),
    )
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["root", "table", "kit", "out"]:
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
