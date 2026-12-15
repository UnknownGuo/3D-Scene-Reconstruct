"""Join already coded two-view readings to the unfiltered probability sample.

Run from the repository root against the original private sample workspace.
The public ledger contains no projections, faces, positions or photographs.
"""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from scratch.m3.qa import area_sample as sample
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest


LEGEND = {
    "d": "dark",
    "e": "edge",
    "m": "mixed_or_unclear_class",
    "o": "occlusion_or_disagreement",
}
OUTCOMES = ["missing", "no_pair", "unclear", "unlabelled_readable", "disagree", "agree"]
OBSTACLES = ["field_of_view", "same_face", "quality", "separation"]
HERE = Path(__file__).resolve().parent
SAMPLE = HERE.parents[2] / "reports/m3/fullA_area_sample_20261216.json"


def decode(readings, n):
    entries = readings["entries"]
    if (
        readings["legend"] != LEGEND
        or readings["reviewer"] != "codex"
        or n <= 0
        or not isinstance(entries, list)
        or any(not isinstance(line, str) for line in entries)
        or [len(s) for s in entries] != [min(20, n - i) for i in range(0, n, 20)]
        or any(ch not in "1234567demo" for s in entries for ch in s)
    ):
        raise ValueError("invalid photo readings")
    return "".join(entries)


def judge(pred, ev, num, c, letter):
    if (
        type(pred) is not int
        or not 0 <= pred <= 8
        or type(ev) is not int
        or ev not in (0, 1, 2)
        or (pred in (0, 8)) != (ev == 0)
        or type(num) is not int
        or num < -1
        or (num == -1) != (pred == 8)
        or (num == -1) != (c is None)
        or (num > 0) != (letter is not None)
    ):
        raise ValueError("invalid prediction or pair")
    if num < 0:
        return "missing", None
    if (
        len(c) != 4
        or any(type(x) is not int for x in c)
        or not 0 <= c[3] <= c[2] <= c[0] <= 136
        or not 0 <= c[1] <= c[0] - c[2]
    ):
        raise ValueError("invalid view counts")
    if not num:
        stage = 0 if c[0] < 2 else 1 if c[2] < 2 else 2 if c[3] < 2 else 3
        return "no_pair", OBSTACLES[stage]
    if c[3] < 2:
        raise ValueError("insufficient views")
    if letter in LEGEND:
        return "unclear", LEGEND[letter]
    if letter not in list("1234567"):
        raise ValueError("invalid reading")
    if pred == 0:
        return "unlabelled_readable", None
    return ("agree" if pred == int(letter) else "disagree"), None


def tabulate(rows, total):
    counts = Counter(r["verdict"] for r in rows)
    n = total["draws"]
    if (
        n != len(rows)
        or set(counts) - set(OUTCOMES)
        or counts["missing"] != total["missing"]
        or counts["no_pair"] != total["no_pair"]
        or total["paired"] != n - counts["missing"] - counts["no_pair"]
    ):
        raise ValueError("draw totals changed")

    def histogram(key, vs):
        return {v: sum(r[key] == v for r in rows) for v in vs}

    return dict(
        **total,
        **{k: counts[k] for k in OUTCOMES[2:]},
        unpaired_reason=histogram("reason", OBSTACLES),
        unclear_reason=histogram("reason", LEGEND.values()),
        readable=sum(counts[k] for k in OUTCOMES[3:]),
        by_evidence={
            tag: {
                key: sum(r["evidence"] == i and r["verdict"] == key for r in rows)
                for key in OUTCOMES
            }
            for i, tag in enumerate(["none", "observed", "inferred"])
        },
        readable_prediction_by_photo=[
            [
                sum(r["predicted"] == i and r["photo"] == str(j) for r in rows)
                for j in range(1, 8)
            ]
            for i in range(8)
        ],
    )


def run(root, coverage, source, out):
    plan = HERE / "area_sample.json"
    readings = HERE / "area_readings.json"
    conf = load_json(plan)
    marks = load_json(readings)
    meta = load_json(SAMPLE)
    if not (
        marks["sample"] == digest(SAMPLE) == digest(source / "summary.json")
        and meta["plan"] == digest(plan)
        and meta["code"] == digest(Path(sample.__file__))
        and meta["product"] == conf["product"] == digest(root / "product/manifest.json")
        and meta["seed"] == conf["seed"]
        and meta["cohort"] == "val"
        and meta["n_views"] == 136
        and conf["outcomes"] == OUTCOMES
        and conf["zones"] == ["EC", "outside"]
    ):
        raise ValueError("wrong sample or source")
    for key, name in [
        ("hidden", "labels_private.json"),
        ("visibility", "visibility_private.json"),
        ("order", "sample_private.npy"),
    ]:
        if meta[key] != digest(source / name):
            raise ValueError("changed private inputs")
    visibility = load_json(source / "visibility_private.json")
    pairs = visibility["records"]
    letters = decode(marks, len(pairs))
    if (
        len(meta["plates"]) != len(marks["entries"])
        or any(
            meta["plates"].get(f"check_{i}.jpg") != digest(source / f"check_{i}.jpg")
            for i in range(1, len(meta["plates"]) + 1)
        )
        or len({v["gi"] for p in pairs for v in p["pair"]}) != meta["unique_images"]
    ):
        raise ValueError("wrong plates or camera inventory")
    m, g, t, reg, lab, ev = sample.zs.verify(root, coverage)
    if (
        meta["coverage"] != m["coverage"]
        or m["classes"][1:] != conf["classes"][1:]
        or g["step"] != conf["step_m"]
    ):
        raise ValueError("source metadata mismatch")
    order = np.load(source / "sample_private.npy", allow_pickle=False)
    if order.dtype != np.dtype("<i8") or not np.array_equal(
        order, sample.draw(reg, conf["per_zone"], conf["seed"])
    ):
        raise ValueError("draw changed")
    ids = t["face"].flat[order]
    rows = load_json(source / "labels_private.json")["rows"]
    notes = visibility["notes"]
    if [r["order"] for r in notes] != (np.flatnonzero(ids >= 0) + 1).tolist():
        raise ValueError("view counts misaligned")
    lookup = {r["order"]: r["counts"] for r in notes}
    j = 0
    actual = []
    for i, (k, raw) in enumerate(zip(order, rows, strict=True), 1):
        z = "EC" if reg.flat[k] & 2 else "outside"
        num = raw["pair"]
        entry = dict(
            order=i,
            zone=z,
            pair=num,
            predicted=int(lab.flat[k]),
            evidence=int(ev.flat[k]),
        )
        if raw != entry:
            raise ValueError("source label mismatch")
        letter = None
        if num > 0:
            if (
                j >= len(pairs)
                or num != j + 1
                or pairs[j]["id"] != num
                or ids[i - 1] != pairs[j]["face"]
            ):
                raise ValueError("pair order or face mismatch")
            letter = letters[j]
            actual.append(pairs[j]["pair"])
            j += 1
        elif num == 0:
            actual.append([])
        verdict, reason = judge(
            entry["predicted"], entry["evidence"], num, lookup.get(i), letter
        )
        raw.update(photo=letter, verdict=verdict, reason=reason)
    if j != len(pairs) or sample.assign(ids >= 0, actual).tolist() != [
        r["pair"] for r in rows
    ]:
        raise ValueError("wrong validation inventory")
    totals = {
        z: tabulate([r for r in rows if r["zone"] == z], meta["totals"][z])
        for z in conf["zones"]
    }
    publish(
        out,
        dict(
            sample=digest(SAMPLE),
            readings=digest(readings),
            code=digest(Path(__file__)),
            product=conf["product"],
            cohort="val",
            reviewer=marks["reviewer"],
            human_verified=False,
            photo=conf["classes"],
            unclear=LEGEND,
            predictions=m["classes"] + ["missing"],
            evidence=m["evidence"],
            totals=totals,
            rows=rows,
            note="Per-zone diagnostic, all draws kept. Photo columns 1..7, model rows 0..7. Surfaces, visibility and readability condition the comparison. Do not extrapolate agreement to the entire zone or average zones. No change to the baseline or use of sealed test photos.",
        ),
    )
    for z, x in totals.items():
        print(z, {k: x[k] for k in [*OUTCOMES, "unpaired_reason", "unclear_reason"]})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "coverage", "source", "out"):
        p.add_argument(key, type=Path)
    run(**vars(p.parse_args()))
