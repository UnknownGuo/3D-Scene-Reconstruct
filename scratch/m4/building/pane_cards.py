"""Review nested facade hypotheses on visible paired validation photographs.

Stratified sample for error diagnosis only: neither human glass truth nor
an unbiased accuracy estimate. Repeated, separated only, single only and
unselected regions are shuffled before the reader sees either hypothesis.
"""

from pathlib import Path
import argparse
import cv2
import numpy as np
from scratch.m3.qa import proposal_cards
from scratch.m3.qa.blind_samples import card
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest
from scratch.m4 import holdout, evaluation
from scratch.m4.building import panes


def pool(weights, eligible, labels, opt):
    ids = []
    rng = np.random.default_rng(opt["seed"])
    if np.any(weights[eligible] <= 0) or not np.isfinite(weights[eligible]).all():
        raise ValueError("impossible face area")
    for k in range(len(panes.NAMES) + 1):
        ix = np.flatnonzero(eligible & (labels == k))
        order = np.argsort(rng.exponential(size=len(ix)) / weights[ix])
        ids.extend(ix[order[: opt["pool_per_label"]]])
    return np.array(ids, dtype=int)


def sheets(out, items, rows, opt):
    size = opt["side"]
    cards = np.empty((len(rows), 2, size, size, 3), "u1")
    jobs = {}
    for i, row in enumerate(rows):
        for j, d in enumerate(row["pair"]):
            jobs.setdefault(d["gi"], []).append((i, j, d))
    for gi, jobs_here in jobs.items():
        image = evaluation.photo(items[gi])
        for i, j, d in jobs_here:
            cards[i, j] = card(
                image, items[gi][0][-1], d["uv"], opt["width_m"][j] / d["mpp"], size
            )
    photos = {}
    for offset in range(0, len(rows), 20):
        nr = min(5, (len(rows) - offset + 3) // 4)
        sheet = np.full((nr * (size + 22), 4 * (2 * size + 6), 3), 26, np.uint8)
        for j, row in enumerate(rows[offset : offset + 20]):
            x, y = (j % 4) * (size * 2 + 6), (j // 4) * (size + 22)
            sheet[y : y + size, x : x + size * 2] = np.concatenate(
                cards[offset + j], axis=1
            )
            cv2.putText(
                sheet,
                str(row["id"]),
                (x + 4, y + size + 16),
                0,
                0.55,
                (245, 245, 245),
                1,
                cv2.LINE_AA,
            )
        path = out / f"check_{1 + offset // 20}.jpg"
        if not cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 96]):
            raise IOError(path)
        photos[path.name] = digest(path)
    return photos


def run(root, folder, hypotheses, frozen, selection, views, options, out):
    b, _ = holdout.load_scene(root)
    _, a = panes.load(folder, hypotheses)
    opt = load_json(options)
    items = evaluation.load(frozen, selection, views, "val")
    xyz = b.v[b.f[a["fid"]]].astype(float)
    areas = 0.5 * np.linalg.norm(
        np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]), axis=1
    )
    strata = a["tags"].sum(1)
    pos = pool(areas, a["eligible"], strata, opt)
    ids = a["fid"][pos]
    pts, pairs = proposal_cards.pairs(b, ids, items, opt)
    valid = np.array(list(map(bool, pairs)), bool)
    # Pool has already been sampled in proportion to face area.
    pick = proposal_cards.spaced(pts, strata[pos], valid, np.ones(len(ids)), opt)
    rows = [dict(id=j + 1, face=int(ids[q]), pair=pairs[q]) for j, q in enumerate(pick)]
    out.mkdir(exist_ok=False, parents=True)
    plates = sheets(out, items, rows, opt)
    publish(
        out / "samples.json",
        dict(
            code=digest(Path(__file__)),
            pairing=digest(Path(proposal_cards.__file__)),
            options=opt,
            views=digest(views / "views.json"),
            source=digest(hypotheses / "panes.json"),
            pool=len(ids),
            visible=int(valid.sum()),
            plates=plates,
            rows=rows,
        ),
    )
    print(len(rows), "from", int(valid.sum()), "visible", digest(out / "samples.json"))


def tabulate(which, reading):
    if len(which) != len(reading) or not set(reading) <= set("wso?"):
        raise ValueError("inexact read")
    d = {}
    table = {}
    for k, name in enumerate(("unselected", *panes.NAMES)):
        for mask, record in [(which == k, d), (which >= k, table)]:
            val = np.asarray(list(reading))[mask]
            record[name] = {c: int((val == c).sum()) for c in ("w", "s", "o", "?")}
    return dict(strata=d, nested_on_sample=table)


def score(folder, hypotheses, out, sha, reading):
    path = out / "samples.json"
    info = load_json(path)
    if (
        digest(path) != sha
        or info["source"] != digest(hypotheses / "panes.json")
        or info["code"] != digest(Path(__file__))
        or any(digest(out / k) != v for k, v in info["plates"].items())
        or (out / "score.json").exists()
    ):
        raise ValueError("invalid sampling context or previously read")
    _, source = panes.load(folder, hypotheses)
    ids = np.array([row["face"] for row in info["rows"]], int)
    loc = np.searchsorted(source["fid"], ids)
    if len(np.unique(ids)) != len(ids) or not np.array_equal(source["fid"][loc], ids):
        raise ValueError("lost sampling correspondence")
    stats = tabulate(source["tags"][loc].sum(1), reading)
    publish(
        out / "score.json",
        dict(
            samples=sha,
            reading=reading,
            stats=stats,
            reader="Codex",
            codes={
                "w": "visually window-like at centre",
                "s": "solid, rail or equipment",
                "o": "visible open recess",
                "?": "unresolved",
            },
            warning="Paired val crops, stratified by disagreement. Incomplete and not an independent human annotation. Appearance does not identify electromagnetic material.",
        ),
    )
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "root",
        "folder",
        "hypotheses",
        "frozen",
        "selection",
        "views",
        "options",
        "out",
    ):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
