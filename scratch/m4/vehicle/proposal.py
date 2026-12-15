"""Calibrate a selective sedan/SUV proposer with local, weak training annotations.

Score every target against training exemplars outside its neighborhood. No
target labels enter the solve. Repeated or rare bodies require independent
appearance evidence and a compatible metric asset. Preserve all rejections.
"""

import argparse
from collections import Counter
from pathlib import Path
import numpy as np

from scratch.m3.train_workspace import digest
from scratch.m3.rf.solve import load_json, publish
from scratch.m4.vehicle import descriptors as dd, fit_library as fit, recognize


def inputs(root):
    a = root / "tracks.json"
    b = root / "crops/plan.json"
    c = root / "clip/image_scores.json"
    d = root / "dino/binding.json"
    f = root / "aligned/alternatives.json"
    props, cfg, cp, dt, options = map(load_json, [a, b, c, d, f])
    if (
        cfg["split"] != "train"
        or props["split"] != "train"
        or cfg["tracks"] != digest(a)
        or dt["plan"] != digest(b)
        or cp["plan"] != digest(b)
        or cp["code"] != digest(Path(recognize.__file__))
        or dt["code"] != digest(Path(dd.__file__))
        or options["code"] != digest(Path(fit.__file__))
        or digest(root / "dims/fits.json") != options["fits"]
        or load_json(root / "dims/fits.json")["tracks"] != digest(a)
        or len(cfg["objects"]) != len(props["tracks"])
        or len(options["objects"]) != len(props["tracks"])
    ):
        raise ValueError("unbound recognition or shape evidence")
    names, seq = recognize.prompts(cfg["options"])
    if names != cp["classes"] or seq != cp["prompts"]:
        raise ValueError("changed classes")
    rows = [e for p in cfg["objects"] for e in p["images"]]
    ids = [r["index"] for r in rows]
    recognize.validate(cp["rows"], ids, names)
    for x, y in zip(cp["rows"], rows):
        if (
            any(x[k] != y[k] for k in ("index", "track", "task", "gi"))
            or x["gi"] % 5 == 0
        ):
            raise ValueError("mixed training views")
    features = []
    for file, meta in (
        (root / "clip/vectors.npz", cp),
        (root / "dino/features.npz", dt),
    ):
        if digest(file) != meta["sha256"]:
            raise ValueError("feature archive changed")
        with np.load(file) as z:
            if not np.array_equal(ids, z["views"]) or len(z["images"]) != len(ids):
                raise ValueError("wrong view IDs")
            x = z["images"]
            features.extend([x] if x.ndim == 2 else x.transpose((1, 0, 2)))
    if any(
        not np.isfinite(x).all()
        or not np.allclose(np.linalg.norm(x, axis=1), 1.0, atol=1.0e-4)
        for x in features
    ):
        raise ValueError("invalid features")
    index = {key: k for k, key in enumerate(ids)}
    out = []
    for p, q, r in zip(cfg["objects"], props["tracks"], options["objects"]):
        if not p["track"] == q["track"] == r["track"]:
            raise ValueError("broken group binding")
        chosen = [e["index"] for e in p["images"] if e["task"] == "fit"]
        if (
            not set(chosen) <= set(p["fit"])
            or set(chosen) & set(p["check"])
            or len(chosen) < 2
        ):
            raise ValueError("internal check in proposal")
        ix = [index[j] for j in chosen]
        per_view = np.column_stack([x[ix] for x in features])
        pooled = np.concatenate([dd.unit(x[ix].mean(0)) for x in features])
        sims = np.array([cp["rows"][k]["prompt_logits"] for k in ix]).mean(2)
        pairs = {
            (props["views"][k]["gi"], props["views"][k]["box_id"]) for k in q["views"]
        }
        out.append(
            dict(
                track=q["track"],
                features=pooled,
                per_view=per_view,
                keys=pairs,
                center=np.asarray(q["center"])[:2],
                similarities=sims,
                matches=r["matches"],
            )
        )
    return (
        out,
        names,
        dict(
            files={str(x.relative_to(root)): digest(x) for x in (a, b, c, d, f)},
            clip=cp["files"],
            model=dt["options"],
            library=options["library"],
            prompts=seq,
        ),
    )


def guard(rows, target, dist):
    return np.asarray(
        [
            np.linalg.norm(v["center"] - target["center"]) > dist
            and not (v["keys"] & target["keys"])
            for v in rows
        ]
    )


def discriminate(x, y, t, alpha):
    if alpha <= 0 or x.ndim != 2 or y.shape != (len(x),) or set(y) != {-1, 1}:
        raise ValueError("invalid calibration")
    # Center both variables. Leave off the intercept for a class-balanced decision.
    center = x.mean(0)
    basis = x - center
    beta = np.linalg.solve(basis @ basis.T + alpha * np.eye(len(x)), y - y.mean())
    s = (t - center) @ basis.T @ beta
    if not np.isfinite(s).all():
        raise ValueError("invalid score")
    return s


def proposal(example, rows, y, names, opt):
    idx = guard(rows, example, opt["guard_m"])
    train = y[idx]
    reason = []
    score = None
    votes = 0
    choice = None
    sizes = [int((train == label).sum()) for label in (-1, 1)]
    raw = example["similarities"]
    top, second = np.argsort(raw.mean(0))[-2:][::-1]
    alternative = names[top]
    gap = float((raw[:, top] - raw[:, second]).mean())
    count = int(np.sum(raw.argmax(1) == top))
    if alternative not in ("suv", "sedan") and gap >= opt["rare_disagreement"]:
        if (
            alternative not in ("other", "background")
            and gap >= opt["rare_margin"]
            and count >= opt["rare_votes"]
        ):
            choice = alternative
        else:
            reason.append("special_or_noncar")
    elif min(sizes) < opt["min_per_group"]:
        reason.append("insufficient_references")
    else:
        matrix = np.array([u["features"] for u in rows])[idx]
        scores = discriminate(
            matrix,
            train,
            np.vstack([example["features"], example["per_view"]]),
            opt["ridge"],
        )
        score = float(scores[0])
        votes = int(np.sum(scores[1:] * score > 0))
        if abs(score) < opt["margin"] or votes < len(raw) * opt["agreement"]:
            reason.append("uncertain_type")
        else:
            choice = "suv" if score > 0 else "sedan"
    ok = [k for k, v in example["matches"].items() if not v["reasons"]]
    if not ok:
        reason.append("no_compatible_pose")
    elif choice and choice not in ok:
        reason.append("type_pose_conflict")
    if (
        choice
        and choice in ok
        and not example["matches"][choice]["heading"]["resolved"]
    ):
        reason.append("front_unresolved")
    return dict(
        track=example["track"],
        compatible=ok,
        proposal=choice,
        raw_top=alternative,
        raw_gap=gap,
        raw_votes=count,
        anchors_after_exclusion=sizes,
        axis_score=score,
        type_votes=votes,
        fit_views=len(raw),
        reasons=reason,
    )


def run(training, folder, options, out):
    opt = load_json(options)
    anchors, names, a = inputs(training)
    cases, n2, b = inputs(folder)
    if n2 != names or any(
        a[k] != b[k] for k in ("clip", "model", "library", "prompts")
    ):
        raise ValueError("mismatched model or asset")
    labels = training / "visual_sample.json"
    q = load_json(labels)
    if (
        digest(labels) != opt["training_labels"]
        or q["crops"] != a["files"]["crops/plan.json"]
    ):
        raise ValueError("wrong weak annotations")
    values = {"sedan": -1, "suv": 1}
    rows = [z for z in anchors if q["labels"][str(z["track"])] in values]
    y = np.array([values[q["labels"][str(row["track"])]] for row in rows])
    items = [proposal(e, rows, y, names, opt) for e in cases]
    summary = dict(
        tracks=len(items),
        reasons=dict(Counter(k for x in items for k in x["reasons"])),
        suggestions=dict(Counter(z["proposal"] for z in items if z["proposal"])),
        matched=sum(z["proposal"] in z["compatible"] for z in items),
        with_heading=sum(not z["reasons"] for z in items),
    )
    out.mkdir(parents=True, exist_ok=False)
    publish(
        out / "proposal.json",
        dict(
            options=opt,
            code=digest(Path(__file__)),
            anchor_inputs=a,
            scene=b,
            summary=summary,
            objects=items,
            note="Weak labels from L1 training photos. Exclude nearby and shared detections per target. Not validation truth. No template applied by this stage.",
        ),
    )
    print(summary)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ["training", "folder", "options", "out"]:
        ap.add_argument(key, type=Path)
    run(**vars(ap.parse_args()))
