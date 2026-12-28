"""Evaluate every mode before ranking. Publish a complete, replayable replacement ledger."""

from collections import Counter
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from coreio import load, outputs_match, require, save, sha
from ..assessment import CandidateRejected, Terrain, evaluate_prepared, prepare
from ..assessment.precision import compare_panels
from ..candidates import ALTERNATIVES, MODES, generate
from ..welded.exchange import put, read
from .conflicts import Contacts, replay
from .decisions import unique_rows
from .observations import Survey
from .policy import decision, priority
from .snapshot import Inputs, resolve


def _read(part, site, *, coded=False):
    require(sha(part.path) == part.digest, "stale input: " + part.path.stem)
    q = read(part.path, coded=coded)
    require(
        q["kind"] == part.kind and q["site"] == site and q["oid"] == part.path.stem,
        "changed source object identity",
    )
    require(sha(part.path) == part.digest, "changed source bytes")
    return q


def _terrain(root, snapshot):
    with np.load(root / "assembly/land.npz", allow_pickle=False) as land:
        fields = {key: land[key] for key in ("h", "cls", "src", "w", "level")}
    fields["terrain"] = _read(snapshot.parts[0], snapshot.inputs.site, coded=True)
    return Terrain(fields)


def assess(context, contacts, inherited):
    """Keep the same comparison samples for every proposal, including failed trials."""
    masks = context["masks"]
    cues = masks["roof_with_cues"]
    points = context["X"][masks["roof"]]
    pool = generate(
        context["q"],
        points,
        cues=(context["X"][cues], context["N"][cues]),
        normals=context["N"][masks["roof"]],
        noise_m=context["description"]["noise_m"],
        foot=context["foot"],
    )
    results = []
    winner = None
    for mode, candidate, reason in pool:
        if candidate is None:
            require(bool(reason), "unexplained missing proposal")
            results.append(
                dict(
                    mode=mode, generated=False, eligible=False, reasons=["generation"], issue=reason
                )
            )
            continue
        try:
            if mode in ALTERNATIVES:
                compare_panels(context, candidate["meta"]["fit"])
            _, trial, before = evaluate_prepared(context, candidate)
        except CandidateRejected as exc:
            results.append(
                dict(
                    mode=mode,
                    generated=True,
                    eligible=False,
                    reasons=["invalid_geometry"],
                    issue=str(exc),
                )
            )
            continue
        trial.update(
            mode=mode,
            neighbors=contacts.check(candidate),
            inherited_neighbors=inherited.check(candidate, subtract=context["q"]),
        )
        trial.update(decision(candidate, context, trial, before))
        results.append(trial)
        if trial["eligible"] and (winner is None or priority(trial) < priority(winner[0])):
            winner = (trial, candidate)
    require(tuple(row["mode"] for row in results) == MODES, "incomplete trial roster")
    return results, winner


def _publish_object(stage, candidate):
    path = put(stage, **candidate)
    check = read(path)
    require(
        all(
            np.array_equal(check[key], candidate[key])
            for key in ("v", "f", "groups", "evidence", "mat", "transform")
        ),
        "candidate round trip",
    )
    return dict(
        id=candidate["oid"],
        kind="building",
        sha256=sha(path),
        method=candidate["meta"]["fit"]["kind"],
        n_f=len(candidate["f"]),
    )


def _review(coarse, snapshot, stage, binding):
    inputs = snapshot.inputs
    site = inputs.site
    folder = stage / site
    ground = snapshot.parts[0].digest
    parts = {p.path.stem: p for p in snapshot.parts if p.assembly == "base"}
    objects = {k: _read(p, site) for k, p in parts.items()}
    rows = unique_rows(
        [
            r
            for r in load(coarse / "assembly/inventory.json")
            if r["cls"] == "building" and r["status"] != "candidate"
        ],
        "inventory",
    )
    require(
        rows.keys() == {k for k, q in objects.items() if q["kind"] == "building"},
        "building denominator",
    )
    survey = Survey(coarse) if rows else None
    surface = _terrain(coarse, snapshot) if rows else None
    contacts = Contacts(objects)
    fixed = {}
    for part in snapshot.parts:
        if part.assembly != "inherited" or part.kind == "terrain":
            continue
        obj = _read(part, site, coded=True)
        fixed[obj["oid"]] = {k: obj[k] for k in ("oid", "kind", "v", "f")}
    inherited = Contacts(fixed)
    picks, best, decisions = {}, {}, {}
    counts = Counter()
    for key in sorted(rows):
        q = objects[key]
        points, rays = survey.for_building(q, objects)
        context = prepare(q, points, rays, surface)
        trials, winner = assess(context, contacts, inherited)
        reasons = [r for t in trials for r in t["reasons"]]
        counts.update(reasons)
        report = folder / "reviews" / (key + ".json")
        save(
            report,
            dict(
                id=key,
                site=site,
                base_sha=parts[key].digest,
                terrain_sha=ground,
                observations=context["description"],
                base=context["before"],
                base_neighbors=contacts.check(q),
                trials=trials,
            ),
        )
        decisions[key] = dict(
            id=key,
            site=site,
            base_sha=parts[key].digest,
            replace=False,
            reasons=list(dict.fromkeys(reasons)),
            review_sha=sha(report),
            trials=[
                {
                    k: t[k]
                    for k in ("mode", "generated", "eligible", "reasons", "better", "method")
                    if k in t
                }
                for t in trials
            ],
        )
        if winner:
            best[key], picks[key] = winner
    bad, simultaneous, post = replay(objects, picks)
    final_inherited = [
        inherited.check(picks[key], subtract=objects[key])
        for key in sorted(picks.keys() - bad)
    ]
    require(not any(r["intersections"] for r in final_inherited), "post-swap inherited intrusion")
    post["inherited"] = dict(
        n_scene=len(fixed),
        kinds=Counter(q["kind"] for q in fixed.values()),
        checked_pairs=sum(r["checked_pairs"] for r in final_inherited),
        intersections=[hit for r in final_inherited for hit in r["intersections"]],
    )
    selected = []
    for key, obj in picks.items():
        if key in bad:
            decisions[key]["reasons"] = ["cross_trial_contact"]
            continue
        row = _publish_object(stage, obj)
        selected.append(row)
        t = best[key]
        decisions[key].update(
            replace=True,
            mode=t["mode"],
            method=t["method"],
            reasons=t["better"],
            sha256=row["sha256"],
        )
    ledger = folder / "decisions.json"
    save(
        ledger,
        dict(
            site=site,
            terrain_sha=ground,
            exchange_sha=binding,
            survey=survey.proof if survey else None,
            count=len(rows),
            n_swap=len(selected),
            n_trials=len(rows) * len(MODES),
            trial_reasons=counts,
            n_conflict=len(bad),
            decisions=list(decisions.values()),
            simultaneous=simultaneous,
            post=post,
        ),
    )
    save(
        folder / "ready.json",
        dict(
            site=site,
            n=len(selected),
            n_source=len(rows),
            objects=selected,
            terrain_sha=ground,
            decision_sha=sha(ledger),
        ),
    )


def regularize(coarse: Path, inputs: Inputs, dest: Path) -> Inputs:
    """Read an Outdoor bridge snapshot and build the overlay without modifying any LoD1 file."""
    require(
        inputs.stage == 1 and not dest.exists() and not dest.is_symlink(), "new overlay required"
    )
    receipt = inputs.base.parent / "exchange.json"
    binding = sha(receipt)
    book = load(receipt)
    snapshot = resolve(inputs)
    require(
        (book["site"], book["receipts"], book["geo_sha"])
        == (inputs.site, snapshot.receipts, snapshot.geo_sha),
        "different LoD1 exchange",
    )
    hashes = book["inputs"]
    require(outputs_match(coarse, hashes, hashes), "changed assembly before review")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix=".review-") as folder:
        stage = Path(folder) / "overlay"
        _review(coarse, snapshot, stage, binding)
        require(
            sha(receipt) == binding
            and resolve(inputs) == snapshot
            and all(sha(p.path) == p.digest for p in snapshot.parts if p.assembly == "base")
            and outputs_match(coarse, hashes, hashes),
            "inputs changed during review",
        )
        resolve(replace(inputs, lod22=stage))
        require(not dest.exists() and not dest.is_symlink(), "overlay appeared during review")
        stage.rename(dest)
    return replace(inputs, lod22=dest)
