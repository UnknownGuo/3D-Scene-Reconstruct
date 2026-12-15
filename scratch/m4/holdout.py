"""Compare raw, roof-reviewed, and released labels on a fixed grid of held-out rays.

Same model family on disjoint photos. These are consistency measures, not
annotated truth. Unknown predictions, missing masks and uncovered rays are
reported separately; they never silently leave a common denominator.
"""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from scratch.m3.qa import scene_bundle
from scratch.m3.refine import geometry
from scratch.m3.refine.patch_probe import directions
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest
from scratch.m4 import evaluation, eval_masks


def require_bound(lock, expected, paths):
    if lock is None:
        if expected is not None:
            raise ValueError("missing freeze file")
        return
    if not expected or digest(lock) != expected:
        raise ValueError("invalid freeze file")
    cfg = load_json(lock)
    for f in paths:
        if cfg["inputs"].get(str(f.resolve())) != digest(f):
            raise ValueError("unfrozen evaluation input " + f.name)


def load_scene(root):
    b = scene_bundle.read(root / "bound/mesh_manifest.json", root / "semantic")
    p = root / "product"
    report = load_json(p / "manifest.json")
    if (
        report["binding"] != b.binding
        or report["outputs"]["faces.npz"] != digest(p / "faces.npz")
        or report["classes"] != ["unknown", *b.table.classes]
        or report["faces"] != len(b.f)
    ):
        raise ValueError("inconsistent macro product")
    with np.load(p / "faces.npz") as z:
        if (
            z["source_f_sha1"].item()
            != hashlib.sha1(b.f.astype("<i4").tobytes()).hexdigest()
            or z["source_digest"].item() != b.entry["digest"]
            or z["vocab_sha256"].item() != b.table.digest
            or not np.array_equal(z["matrix"], b.mat)
            or z["classes"].tolist() != b.table.classes
        ):
            raise ValueError("wrong source triangle order or vocabulary")
        variants = {
            "raw": (b.data["source_label_id"], b.data["source_evidence_type"]),
            "roof": (b.data["label_id"], b.data["evidence_type"]),
            "product": (z["label_id"], z["evidence_type"]),
        }
    for lab, ev in variants.values():
        if (
            lab.shape != (len(b.f),)
            or ev.shape != lab.shape
            or lab.dtype != np.uint8
            or lab.max() > 7
            or ev.min() < 0
            or ev.max() > 2
            or np.any((lab == 0) != (ev == 0))
        ):
            raise ValueError("bad labels or evidence")
    return b, variants


def masks(items, views, directory, table, split, expected):
    cfg = load_json(directory / "binding.json")
    key = digest(directory / "binding.json")
    summary = load_json(directory / "evaluation.json")
    if (
        cfg["views"] != digest(views / "views.json")
        or cfg["split"] != split
        or cfg["lock"] != expected
        or cfg["vocabulary"] != table.digest
        or cfg["classes"] != table.classes
        or cfg["backend"] != "cpu_fp32_full_frame"
        or cfg["implementation"] != digest(Path(eval_masks.__file__))
        or cfg["reader"] != digest(Path(evaluation.__file__))
        or summary["binding"] != key
        or [r["gi"] for r in summary["receipts"]] != list(items)
        or summary["total_cars"] != sum(r["cars"] for r in summary["receipts"])
    ):
        raise ValueError("mask index mismatch")
    for row in summary["receipts"]:
        gi = row["gi"]
        cam, path, sha = items[gi]
        file = directory / f"evaluation_{gi}.npz"
        if (
            row != load_json(file.with_suffix(".json"))
            or row["source"] != sha
            or row["sha"] != digest(file)
            or row["binding"] != key
            or digest(path) != sha
        ):
            raise ValueError("changed mask or source")
        with np.load(file) as a:
            if row["cars"] != eval_masks.check(a, gi) or tuple(
                a["label"].shape[::-1]
            ) != tuple(map(int, cam[-1] * min(1.0, cfg["resolution"] / max(cam[-1])))):
                raise ValueError("mask shape or count mismatch")
            yield cam, a["label"], a["vehicles"], a["boxes"]


def rays_for(pix, shape, cam):
    uv = (np.asarray(pix, dtype=float) + 0.5) * (cam[-1] / np.asarray(shape[::-1]))
    ray = directions(uv, cam)
    return np.ascontiguousarray(np.c_[np.broadcast_to(cam[2], ray.shape), ray], "f")


def cast(rt, rays):
    result = rt.cast_rays(rays, nthreads=3)
    f = result["primitive_ids"].numpy().astype(np.int64)
    t = result["t_hit"].numpy()
    f[~np.isfinite(t)] = -1
    return f, t


def matrix(ref, lab, ev):
    if (
        ref.shape != lab.shape
        or ref.shape != ev.shape
        or ref.ndim != 1
        or np.any(ref > 7)
        or np.any(lab > 7)
        or np.any(ev > 2)
        or np.any(ref < 0)
        or np.any(lab < 0)
        or np.any(ev < 0)
        or np.any((ev == 0) != (lab == 0))
    ):
        raise ValueError("bad contingency inputs")
    idx = ev.astype(np.int64) * 64 + ref * 8 + lab
    return np.bincount(idx, minlength=3 * 64).reshape(3, 8, 8)


def ratio(a, b):
    return float(a / b) if b else None


def summarize(m):
    a = m.sum(0)
    count = int(a[1:].sum())
    known = int(a[1:, 1:].sum())
    same = int(a[1:, 1:].trace())
    return dict(
        total=int(a.sum()),
        no_proposal=int(a[0].sum()),
        reference=count,
        both=known,
        agreement=same,
        disagreement=known - same,
        abstention=count - known,
        agree_per_reference=ratio(same, count),
        agree_if_both=ratio(same, known),
        per_label=[
            dict(
                label=k,
                same=int(a[k, k]),
                reference=int(a[k].sum()),
                predictions_on_labelled=int(a[1:, k].sum()),
                abstention=int(a[k, 0]),
                agree_per_reference=ratio(a[k, k], a[k].sum()),
                agree_if_predicted=ratio(a[k, k], a[1:, k].sum()),
            )
            for k in range(1, 8)
        ],
        confusion_ref_by_prediction=a.tolist(),
        by_evidence=m.tolist(),
    )


def cast_grid(rt, cam, lab, grid, region, step):
    h, w = lab.shape
    if not 2 <= step < min(h, w):
        raise ValueError("bad sample spacing")
    y, x = np.mgrid[step // 2 : h : step, step // 2 : w : step]
    ref = lab[y, x].ravel()
    rays = rays_for(np.c_[x.ravel(), y.ravel()], lab.shape, cam)
    idx, depth = cast(rt, rays)
    ok = idx >= 0
    xy = rays[ok, :2] + rays[ok, 3:5] * depth[ok, None]
    hits = {
        k: geometry.contains(xy, grid, region[k])
        for k in ("E", "C", "EC", "outside", "semantic")
    }
    hits["all"] = np.ones(len(xy), bool)
    if not np.array_equal(hits["E"], hits["EC"] | hits["outside"]):
        raise ValueError("region drift")
    return idx[ok], ref[ok], hits, np.bincount(ref[~ok], minlength=8)


def run(
    root,
    coverage,
    frozen,
    selection,
    views,
    directory,
    out,
    split="val",
    step=6,
    lock=None,
    expected=None,
):
    items = evaluation.load(frozen, selection, views, split, lock, expected)
    if split == "test":
        require_bound(
            lock,
            expected,
            [
                root / "product/manifest.json",
                Path(__file__),
                coverage / "coverage_masks.npz",
                coverage / "coverage_summary.json",
            ],
        )
        if step != load_json(lock)["sampling_step_px"]:
            raise ValueError("changed sampling design")
    b, variants = load_scene(root)
    grid, regions = geometry.grid_data(coverage)
    rt = geometry.scene(b.v, b.f)
    summary = {}
    per = []
    absent = np.zeros(8, "i8")
    for cam, lab, _, _ in masks(items, views, directory, b.table, split, expected):
        ids, ref, hits, miss = cast_grid(rt, cam, lab, grid, regions, step)
        absent += miss
        for k, mask in hits.items():
            record = dict(
                gi=cam[0],
                region=k,
                hits=int(mask.sum()),
                references=int(np.count_nonzero(ref[mask])),
            )
            group = summary.setdefault(k, {})
            for name, (pred, ev) in variants.items():
                ix = ids[mask]
                a = matrix(ref[mask], pred[ix], ev[ix])
                group[name] = group.get(name, 0) + a
                record[name + "_same"] = int(a[:, 1:, 1:].sum(0).trace())
                record[name + "_unknown"] = int(a[:, 1:, 0].sum())
                record[name + "_wrong"] = (
                    record["references"]
                    - record[name + "_same"]
                    - record[name + "_unknown"]
                )
            per.append(record)
    out.mkdir(parents=True, exist_ok=False)
    with (out / "per_view.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per[0]))
        w.writeheader()
        w.writerows(per)
    counts = {
        k: {name: summarize(m) for name, m in v.items()} for k, v in summary.items()
    }
    publish(
        out / "consistency.json",
        dict(
            run=digest(Path(__file__)),
            product=digest(root / "product/manifest.json"),
            images=digest(views / "views.json"),
            masks=digest(directory / "evaluation.json"),
            grid=digest(coverage / "coverage_masks.npz"),
            summary=digest(coverage / "coverage_summary.json"),
            split=split,
            lock=expected,
            views=len(items),
            step=step,
            classes=["unknown", *b.table.classes],
            misses_by_proposal=absent.tolist(),
            regions=counts,
            per_view=digest(out / "per_view.csv"),
            note="Pixel-weighted agreement against same-family proposals on held-out photographs. Not human accuracy or independent geodetic truth. Misses have no 3-D region. Unknown and absence are distinct.",
        ),
    )
    for k in ["E", "C", "outside"]:
        for name, s in counts[k].items():
            print(
                k,
                name,
                *(
                    s[x]
                    for x in [
                        "reference",
                        "agreement",
                        "disagreement",
                        "abstention",
                        "agree_per_reference",
                        "agree_if_both",
                    ]
                ),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["root", "coverage", "frozen", "selection", "views", "directory", "out"]:
        p.add_argument(k, type=Path)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--step", type=int, default=6)
    p.add_argument("--lock", type=Path)
    p.add_argument("--expected")
    run(**vars(p.parse_args()))
