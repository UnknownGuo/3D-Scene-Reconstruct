"""Stage an immutable coarse semantic proposal and assess it at existing rays.

Only the training projection can create the patch. The validation command
accepts a frozen patch and never updates it. This is not a material change.
"""

import argparse
from pathlib import Path
import numpy as np
from scratch.m3.qa import context_compare as cmp, trial_validation as tv
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest


def patch_faces(ids, decision, labels, evidence):
    if (
        ids.ndim != 1
        or not len(ids)
        or labels.ndim != 1
        or ids.shape != decision.shape
        or labels.shape != evidence.shape
        or not np.isin(decision, [0, 1, 2, 3, 4, 5, 6, 7]).all()
        or any(v.dtype.kind not in "iu" for v in (ids, decision, labels, evidence))
        or ids.min() < 0
        or ids.max() >= len(labels)
        or not np.all(labels[ids] == 6)
        or not np.isin(evidence[ids], [1, 2]).all()
        or not np.array_equal(cmp.unanimous(ids, decision), decision)
    ):
        raise ValueError("invalid water decision")
    return np.unique(ids[decision == 2])


def source(root, coverage, train, options):
    meta, g, t, reg, labels, e = cmp.zs.verify(root, coverage)
    mask = (labels == 6) & ((reg & 1) > 0)
    product = digest(root / "product/manifest.json")
    raw, ref = cmp.read_scores(train, options, product, g, mask, meta["classes"])
    ids = t["face"][mask]
    strict = cmp.reconcile(raw, ids, t["face"][(labels == 6) & ~mask])
    with np.load(root / "product/faces.npz") as f:
        lab = f["label_id"]
        ev = f["evidence_type"]
        faces = patch_faces(ids, strict, lab, ev)
        if not len(faces) or any(
            np.any(f[k][faces])
            for k in ("vehicle_candidate_id", "building_instance_id")
        ):
            raise ValueError("empty proposal or object overlap")
    if not np.array_equal(np.isin(ids, faces), strict == 2):
        raise ValueError("inconsistent source ids")
    return g, t, reg, labels, e, faces, ev[faces], ref


def stage(root, coverage, train, options, out):
    if out.exists():
        raise FileExistsError(out)
    g, t, reg, labels, e, faces, prior, info = source(root, coverage, train, options)
    changed = np.isin(t["face"], faces)
    if (changed & (((reg & 1) == 0) | (labels != 6))).any():
        raise ValueError("outside or nonwater triangle")
    target = np.where(changed, 2, labels)
    proof = np.where(changed, 2, e)
    summaries = {}
    for key, zone in (
        ("E", (reg & 1) > 0),
        ("EC", (reg & 3) == 3),
        ("outside", (reg & 3) == 1),
    ):
        m = zone & changed
        old = cmp.zs.count(labels[zone], e[zone], g["step"] ** 2)
        new = cmp.zs.count(target[zone], proof[zone], g["step"] ** 2)
        if any(old[k] != new[k] for k in ("missing", "unknown", "total")):
            raise ValueError("footprint changed")
        summaries[key] = dict(
            cells=int(m.sum()),
            from_direct=int((m & (e == 1)).sum()),
            before={k: old[k] for k in cmp.zs.KEYS},
            after={k: new[k] for k in cmp.zs.KEYS},
        )
    out.mkdir(parents=True)
    patch = out / "water_to_paving.npz"
    np.savez_compressed(
        patch,
        source_face=faces,
        old=np.full(faces.shape, 6, np.uint8),
        old_evidence=prior,
        label=np.full(faces.shape, 2, np.uint8),
        evidence=np.full(faces.shape, 2, np.uint8),
    )
    report = dict(
        code=digest(Path(__file__)),
        product=info["inputs"]["product"],
        split="train",
        inputs=digest(train / "summary.json"),
        selection=info["inputs"]["selection"],
        patch=digest(patch),
        changed_faces=len(faces),
        cell_m2=g["step"] ** 2,
        regions=summaries,
        note="Candidate only. Source face IDs are zero-based. Only water to inferred hard ground. Preserve all vertices, top-view holes and unknowns. Rebuild materials before any RF use.",
    )
    publish(out / "patch.json", report)
    with np.load(patch) as delta:
        verify_delta(delta, faces, prior)
    print("read back", len(faces), summaries["E"]["cells"], flush=True)


def verify_delta(delta, faces, prior):
    if (
        set(delta.keys()) != {"source_face", "old", "old_evidence", "label", "evidence"}
        or any(
            delta[k].dtype.kind not in "ui" or delta[k].shape != faces.shape
            for k in delta.keys()
        )
        or not np.array_equal(delta["source_face"], faces)
        or not np.array_equal(delta["old_evidence"], prior)
        or np.any(delta["old"] != 6)
        or np.any(delta["label"] != 2)
        or np.any(delta["evidence"] != 2)
    ):
        raise ValueError("changed or unbound patch")


def audit_matrix(matrix, expected):
    if (
        not np.array_equal(matrix.sum(2), expected)
        or np.any(matrix < 0)
        or matrix.shape != (8, 8, 8)
    ):
        raise ValueError("validation ray baseline changed")
    status = tv.pr.measure(matrix)
    delta = matrix[:, 6, 2]
    if (
        status["changed"] != int(delta[1:].sum())
        or (matrix[0].sum() - np.trace(matrix[0])) != delta[0]
    ):
        raise ValueError("unrelated semantic edits")
    status.update(
        no_reference=int(delta[0]),
        changed_by_reference=delta.tolist(),
        agree_before=int(np.trace(expected[1:, 1:])),
        agree_after=int(np.trace(matrix.sum(1)[1:, 1:])),
    )
    if (
        status["agree_after"] - status["agree_before"] != status["net_agreement"]
        or status["gained"] != delta[2]
        or status["lost"] != delta[6]
    ):
        raise ValueError("agreement count drift")
    return status


def validate(
    root, coverage, train, options, patch, frozen, selection, views, directory, out
):
    pr = tv.pr
    if out.exists():
        raise FileExistsError(out)
    *_, faces, prior, train_info = source(root, coverage, train, options)
    meta = load_json(patch / "patch.json")
    if (
        meta["split"] != "train"
        or meta["code"] != digest(Path(__file__))
        or meta["inputs"] != digest(train / "summary.json")
        or meta["product"] != train_info["inputs"]["product"]
        or meta["patch"] != digest(patch / "water_to_paving.npz")
        or meta["changed_faces"] != len(faces)
    ):
        raise ValueError("foreign patch")
    with np.load(patch / "water_to_paving.npz") as delta:
        verify_delta(delta, faces, prior)
    items = pr.evaluation.load(frozen, selection, views, "val")
    b, variants = pr.holdout.load_scene(root)
    original, ev = variants["product"]
    if not np.all(original[faces] == 6) or not np.array_equal(ev[faces], prior):
        raise ValueError("wrong baseline")
    alt = original.copy()
    alt[faces] = 2
    base = root / "val_consistency"
    info = load_json(base / "consistency.json")
    required = dict(
        run=digest(Path(pr.holdout.__file__)),
        product=meta["product"],
        images=digest(views / "views.json"),
        masks=digest(directory / "evaluation.json"),
        grid=digest(coverage / "coverage_masks.npz"),
        summary=digest(coverage / "coverage_summary.json"),
        per_view=digest(base / "per_view.csv"),
        split="val",
        lock=None,
        views=len(items),
        classes=load_json(root / "product/manifest.json")["classes"],
    )
    if any(info[k] != v for k, v in required.items()):
        raise ValueError("different validation population")
    grid, regions = pr.geometry.grid_data(coverage)
    rt = pr.geometry.scene(b.v, b.f)
    matrices = {k: np.zeros((8, 8, 8), np.int64) for k in pr.ZONES}
    counts = []
    for cam, lab, _, _ in pr.holdout.masks(
        items, views, directory, b.table, "val", None
    ):
        idx, ref, hits, _ = pr.holdout.cast_grid(
            rt, cam, lab, grid, regions, info["step"]
        )
        for k, use in ((k, hits[k]) for k in pr.ZONES):
            ix = idx[use]
            joint = tv.joint(ref[use], original[ix], alt[ix])
            matrices[k] += joint
            if k == "E":
                counts.append(pr.measure(joint))
        if len(counts) % 25 == 0:
            print(len(counts), flush=True)
    if not np.array_equal(matrices["E"], matrices["EC"] + matrices["outside"]) or len(
        counts
    ) != len(items):
        raise ValueError("incomplete replay")
    zones = {
        k: audit_matrix(
            m, np.asarray(info["regions"][k]["product"]["confusion_ref_by_prediction"])
        )
        for k, m in matrices.items()
    }
    if any(
        sum(row[q] for row in counts) != zones["E"][q]
        for q in ("reference", "gained", "lost", "changed")
    ):
        raise ValueError("inconsistent per-view totals")
    report = dict(
        code=digest(Path(__file__)),
        patch=meta,
        baseline=digest(base / "consistency.json"),
        split="val",
        n_views=len(counts),
        step=info["step"],
        regions=zones,
        classes=required["classes"],
        positive=sum(x["net_agreement"] > 0 for x in counts),
        negative=sum(x["net_agreement"] < 0 for x in counts),
        note="Photo masks use a related model. Changes are paired agreement counts, not independent accuracy. No test photographs or product edits.",
    )
    publish(out, report)
    print(zones["E"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    a = p.add_subparsers(dest="task", required=True)
    for name, args in (
        ("stage", ""),
        ("validate", "patch frozen selection views directory"),
    ):
        parser = a.add_parser(name)
        for key in f"root coverage train options {args} out".split():
            parser.add_argument(key, type=Path)
    kw = vars(p.parse_args())
    (stage if kw.pop("task") == "stage" else validate)(**kw)
