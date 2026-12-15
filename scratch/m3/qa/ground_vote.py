"""Measure point-centred paving evidence from separated training exemplars.

No test photos. The only proposed edit is bare soil to paved ground, and
only if an existing surface has reliable local ground support. No edits
are applied. Training answers are fixed before computing the decisions.
"""

from pathlib import Path
import argparse
import numpy as np
from scipy.spatial import cKDTree
from scratch.m3.qa import ground_library as gl, context_pilot as cp
from scratch.m3.train_workspace import digest
from scratch.m3.rf.solve import load_json, publish


def decode(labels, n):
    if (
        not isinstance(labels, str)
        or len(labels) != n
        or not set(labels) <= set("?1234567")
    ):
        raise ValueError("missing label or unsupported class")
    return np.array([int(c) if c != "?" else 0 for c in labels], int)


def library(src, config, readings):
    r = load_json(src / "summary.json")
    q = load_json(readings)
    p = src / "train_private.json"
    z = src / "train_private.npz"
    opts = gl.options(config)
    if (
        r["code"] != digest(Path(gl.__file__))
        or r["split"] != "train"
        or r["options"] != opts
        or r["context"] != digest(Path(gl.cc.__file__))
        or r["features"] != digest(Path(gl.pp.__file__))
        or r["config"] != digest(config)
        or q["training"] != digest(src / "summary.json")
        or q["split"] != "train"
        or r["points"] != digest(p)
        or r["vectors"] != digest(z)
        or any(digest(src / k) != v for k, v in r["photos"].items())
    ):
        raise ValueError("unbound examples")
    n = r["train_examples"]
    values = decode(q["labels"], n)
    with np.load(z) as data:
        a = dict(data)
    rows = load_json(p)["records"]
    if (
        len(rows) != n
        or a["sources"].shape != a["features"].shape[:2]
        or a["sources"].shape[0] != n + r["earlier_checks"]
        or any(
            i != d["id"]
            or d["face"] != a["ids"][i - 1]
            or not np.array_equal(d["xyz"], a["xyz"][i - 1])
            or [x["gi"] for x in d["pair"]] != list(a["sources"][i - 1, :2])
            for i, d in enumerate(rows, 1)
        )
        or not a["ground_ok"][:n].all()
        or gl.pp.split(a["xyz"][:n], opts["split"]).any()
        or cKDTree(a["xyz"][:n, :2]).query(a["xyz"][n:, :2])[0].min()
        < opts["exclusion_m"]
        or np.intersect1d(a["ids"][:n], a["ids"][n:]).size
    ):
        raise ValueError("training and diagnostics overlap or have missing evidence")
    keep = np.flatnonzero(values > 0)
    if len(keep) == 0:
        raise ValueError("no readable examples")
    cells = np.floor(a["xyz"][keep, :2] / opts["split"]["salt_cell_m"]).astype(np.int64)
    group = np.unique(cells, axis=0, return_inverse=True)[1].ravel()
    ref = (a["pooled"][keep], values[keep], group)
    return r, values, a, ref


def unanimous(vec, ref, k):
    """Nearest k different reference cells must agree. Do not break cross-class ties."""
    proto, labels, blocks = ref
    if (
        vec.ndim != 2
        or proto.ndim != 2
        or proto.shape != (len(labels), vec.shape[1])
        or labels.shape != blocks.shape
        or labels.ndim != 1
        or labels.dtype.kind not in "iu"
        or ((labels < 1) | (labels > 7)).any()
        or type(k) is not int
        or k < 2
        or len(np.unique(blocks)) < k
        or not np.isfinite(proto).all()
        or not np.isfinite(vec).all()
        or not np.allclose(np.linalg.norm(vec, axis=1), 1, atol=1e-5)
        or not np.allclose(np.linalg.norm(proto, axis=1), 1, atol=1e-5)
    ):
        raise ValueError("invalid nearest cell query")
    res = np.zeros(len(vec), np.uint8)
    for i in range(0, len(vec), 2048):
        scores = vec[i : i + 2048] @ proto.T
        order = np.arange(len(scores))
        mask = np.ones(len(scores), bool)
        picked = np.zeros(len(scores), int)
        for j in range(k):
            best = scores.argmax(1)
            y = labels[best]
            peak = scores[order, best]
            ambiguous = ((scores == peak[:, None]) & (labels != y[:, None])).any(1)
            if not j:
                picked = y
            mask &= ~ambiguous & (picked == y)
            scores[blocks == blocks[best, None]] = -np.inf
        res[i : i + len(scores)] = np.where(mask, picked, 0)
    return res


def compare_vectors(features, sources, pooled, ref, opts):
    cfg = opts["sight"]
    valid = sources != -1
    n = valid.sum(axis=1)
    if (
        features.ndim != 3
        or sources.shape != features.shape[:2]
        or sources.dtype.kind not in "iu"
        or np.any(sources[valid] < 0)
        or np.any(sources[valid] % 5 == 0)
        or (n > cfg["max_views"]).any()
        or np.any(
            (np.diff(np.sort(sources, axis=1), axis=1) == 0)
            & (np.sort(sources, axis=1)[:, 1:] >= 0)
        )
        or features[~valid].any()
        or pooled[n == 0].any()
        or not np.allclose(
            gl.normalize(features[n > 0].sum(1)), pooled[n > 0], atol=1e-6
        )
    ):
        raise ValueError("mixed or duplicated training rays")
    pred = np.zeros(sources.shape, int)
    pred[valid] = unanimous(features[valid], ref, opts["neighbours"])
    center = np.zeros(len(n), int)
    center[n > 0] = unanimous(pooled[n > 0], ref, opts["neighbours"])
    yes = ((pred == center[:, None]) & (center[:, None] > 0)).sum(1)
    enough = (yes >= cfg["min_views"]) & (yes >= n * cfg["min_agreement"])
    return center, n, yes, np.where(enough, center, 0)


def change(base, ground, label):
    if (
        base.shape != ground.shape
        or label.shape != base.shape
        or ground.dtype != bool
        or base.ndim != 1
    ):
        raise ValueError("mismatched ground mask")
    return np.where(ground & (base == 5) & (label == 2), 2, base)


def evaluate_set(inp, ref, opt, which):
    return compare_vectors(
        inp["features"][which], inp["sources"][which], inp["pooled"][which], ref, opt
    )


def check_train(a, labels, opt):
    """Compare with training readings with each query's own 35m block removed."""
    n = len(labels)
    cells = np.floor(a["xyz"][:n, :2] / opt["split"]["salt_cell_m"]).astype(np.int64)
    group = np.unique(cells, axis=0, return_inverse=True)[1].ravel()
    pred = np.zeros(n, int)
    for i in np.unique(group):
        hold = np.flatnonzero(group == i)
        keep = np.flatnonzero((group != i) & (labels > 0))
        ref = (a["pooled"][keep], labels[keep], group[keep])
        pred[hold] = evaluate_set(a, ref, opt, hold)[3]
    base = a["baseline"][:n]
    new = change(base, a["ground_ok"][:n], pred)
    table = np.zeros((8, 8), int)
    np.add.at(table, (labels, pred), 1)
    return dict(
        cells=len(np.unique(group)),
        reference_cells=len(np.unique(group[labels > 0])),
        labels_by_centre=table.tolist(),
        proposed=cp.compare(base, new, labels),
        soil_examples=int((labels == 5).sum()),
        soil_read_as_paved=int(((labels == 5) & (pred == 2)).sum()),
    )


def fit(src, config, readings, out):
    if out.exists():
        raise FileExistsError(out)
    r, labels, a, ref = library(src, config, readings)
    n = len(labels)
    opt = r["options"]
    cross = check_train(a, labels, opt)
    nearest, views, yes, pred = evaluate_set(a, ref, opt, slice(n, None))
    base = a["baseline"][n:]
    ground = a["ground_ok"][n:]
    proposed = change(base, ground, pred)
    rows = [
        dict(
            ordinal=i + 1,
            views=int(views[i]),
            pooled=int(nearest[i]),
            support=int(yes[i]),
            agreed=int(pred[i]),
            ground=bool(ground[i]),
            original=int(base[i]),
            proposed=int(proposed[i]),
        )
        for i in range(len(base))
    ]
    data = dict(
        training=r,
        library=digest(src / "summary.json"),
        training_labels=labels.tolist(),
        labels_sha=digest(readings),
        code=digest(Path(__file__)),
        train_check=cross,
        split="train",
        sample=rows,
    )
    publish(out, data)
    print(
        "train cell checks",
        cross["proposed"],
        "prior proposals",
        int((proposed != base).sum()),
    )


def audit(src, config, readings, out, answers, report):
    if report.exists():
        raise FileExistsError(report)
    r, labels, a, ref = library(src, config, readings)
    p = load_json(out)
    old = load_json(answers)
    if (
        p["library"] != digest(src / "summary.json")
        or p["labels_sha"] != digest(readings)
        or labels.tolist() != p["training_labels"]
        or p["training"] != r
        or p["split"] != "train"
        or p["code"] != digest(Path(__file__))
        or r["sample"] != old["sources"]["sample"]
        or old["classes"] != r["classes"]
        or r["product"] != old["product"]
        or old["split"] != "val"
    ):
        raise ValueError("unbound observations")
    n = len(labels)
    nearest, views, yes, pred = evaluate_set(a, ref, r["options"], slice(n, None))
    base = a["baseline"][n:]
    ground = a["ground_ok"][n:]
    proposed = change(base, ground, pred)
    for i, (o, t) in enumerate(zip(old["sample"], p["sample"], strict=True)):
        if (
            o["ordinal"] != i + 1
            or o["ordinal"] != t["ordinal"]
            or old["strata"][o["group"] - 1]["label"] != t["original"]
            or t["original"] != base[i]
            or t["proposed"] != proposed[i]
            or t["views"] != views[i]
            or t["agreed"] != pred[i]
            or t["pooled"] != nearest[i]
            or t["support"] != yes[i]
            or t["ground"] != ground[i]
        ):
            raise ValueError("replay failed")
    observed = np.array([point["photo"] or 0 for point in old["sample"]])

    def compare(m):
        return cp.compare(base[m], proposed[m], observed[m])

    data = dict(
        **p,
        train_receipt=digest(out),
        previous=digest(answers),
        all=compare(base >= 0),
        soil=compare(base == 5),
        paving=compare((base == 5) & (observed == 2)),
        note="Macro7 only. Library labels assigned by Codex on shuffled pairs of training photos before comparing. Zero denotes unclear. Uses existing DINOv3 tokens interpolated at the exact projected site. The frozen encoder still has context. Each neighbour must come from a different spatial cell. Training leave-one-cell-out checks are diagnostics. Prior examples motivated the review and are never independent acceptance data. No model edits.",
    )
    publish(report, data)
    print(data["all"], data["paving"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    for mode, extra in (("fit", ""), ("audit", "answers report")):
        a = sub.add_parser(mode)
        for k in ("src config readings out " + extra).split():
            a.add_argument(k, type=Path)
    kw = vars(p.parse_args())
    (fit if kw.pop("mode") == "fit" else audit)(**kw)
