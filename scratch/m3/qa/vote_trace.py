"""Reconstruct per-view evidence for a bound diagnostic sample.

Only project the chosen original triangle bounds. Ray hits and weight updates
must reproduce the saved production per-face totals before reporting. No
validation imagery is used for votes. Only the sample positions use val.
"""

import argparse
from pathlib import Path
import numpy as np
from scratch.m3.qa import stratified_sample as strata, zone_summary as zs
from scratch.m3.refine.patch_probe import setup
from scratch.m3.refine.geometry import scene
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest


def target_pixels(tri, cam, wh):
    """Conservative boxes for candidate rays. Check completeness against the vote log."""
    import cv2

    _, _, origin, rot, k, d, full = cam
    q = (tri - origin) @ rot.T
    # A target intersecting the camera plane needs a full-image pass.
    if ((q[:, :, 2].min(1) <= 0) & (q[:, :, 2].max(1) > 0)).any():
        return np.arange(np.prod(wh))
    good = np.all(q[:, :, 2] > 0, axis=1) & np.all(
        np.abs(q[:, :, :2]) < q[:, :, 2:] * full / np.diag(k)[:2], axis=(1, 2)
    )
    if not good.any():
        return np.empty(0, int)
    uv = cv2.projectPoints(q[good].reshape(-1, 3), np.zeros(3), np.zeros(3), k, d)[
        0
    ].reshape(-1, 3, 2)
    pts = uv * (np.asarray(wh) / full)
    lo = np.clip(np.floor(pts.min(1)).astype(int) - 1, 0, wh)
    hi = np.clip(np.ceil(pts.max(1)).astype(int) + 1, 0, wh)
    dx, dy = (hi - lo).T
    pop = dx * dy
    boxes = np.repeat(np.arange(len(lo)), pop)
    offset = np.arange(pop.sum()) - np.repeat(np.cumsum(pop) - pop, pop)
    xx = lo[boxes, 0] + offset % dx[boxes]
    yy = lo[boxes, 1] + offset // dx[boxes]
    return np.unique(yy * wh[0] + xx)


def rays(cam, wh, indices):
    import cv2

    _, _, c, rot, k, d, full = cam
    mat = k.copy()
    mat[:2, :] *= (np.asarray(wh) / full)[:, None]
    y, x = np.divmod(indices, wh[0])
    pts = np.column_stack((x + 0.5, y + 0.5))
    uv = cv2.undistortPoints(pts.reshape(-1, 1, 2), mat, d).reshape(-1, 2)
    direction = np.c_[uv, np.ones(len(pts))] @ rot
    return direction / np.linalg.norm(direction, axis=1, keepdims=True)


def artifact(seg, receipts, cam, vocab, config):
    gi, rel, _, _, _, _, wh = cam
    key = f"seg_{gi}"
    path = seg / "A" / key
    done = path.with_suffix(".done.json")
    if digest(done) != receipts[key]:
        raise ValueError("mismatched receipt")
    status = load_json(done)
    if (
        status["status"] != "complete"
        or status["global_index"] != gi
        or status["image"] != rel
        or gi % 5 == 0
    ):
        raise ValueError("not a verified train frame")
    if (
        status["vocab_sha256"] != vocab
        or status["config_sha256"] != config
        or digest(path.with_suffix(".json")) != status["json_sha256"]
    ):
        raise ValueError("foreign label map")
    meta = load_json(path.with_suffix(".json"))
    if list(wh) != meta["source_wh"]:
        raise ValueError("image dimensions changed")
    return path.with_suffix(".npz"), status, meta["label_wh"]


def per_view(rt, cam, tri, local, seg, receipts, config, meta, normal):
    import gate3_vote as gv

    path, record, wh = artifact(seg, receipts, cam, meta["vocab_sha256"], config)
    chosen = target_pixels(tri, cam, wh)
    if not len(chosen):
        return None
    dirs = rays(cam, wh, chosen)
    ray = np.column_stack((np.broadcast_to(cam[2], dirs.shape), dirs))
    hit = rt.cast_rays(np.ascontiguousarray(ray, np.float32), nthreads=1)
    dist = hit["t_hit"].numpy()
    face = hit["primitive_ids"].numpy().astype(np.int64)
    face[~np.isfinite(dist)] = -1
    focus = np.flatnonzero(local[face] >= 0)
    if not len(focus):
        return None
    if digest(path) != record["npz_sha256"]:
        raise ValueError("altered masks")
    with np.load(path) as z:
        if (
            list(z["label_map"].shape) != list(wh[::-1])
            or z["conf_map"].shape != z["label_map"].shape
            or z["global_index"].item() != cam[0]
        ):
            raise ValueError("wrong mask dimensions")
        lab = z["label_map"].ravel()[chosen[focus]].astype(int)
        cs = z["conf_map"].ravel()[chosen[focus]].astype(np.float32)
    fids = local[face[focus]]
    geo = np.unique(fids)
    match = np.unique(fids[lab > 0])
    norm = hit["primitive_normals"].numpy()[focus]
    cos = np.abs(np.einsum("ij,ij->i", norm, dirs[focus]))
    weight = cs * np.clip(cos, 0, 1) / (1 + (dist[focus] / gv.D0) ** 2)
    ok = np.zeros(len(lab), bool)
    for cl in np.unique(lab[lab > 0]):
        m = lab == cl
        ok[m] = gv.normal_ok(meta["classes"][cl], normal[fids[m]])
    ok &= np.isfinite(weight) & (weight > 0)
    ix, add, counts = gv.vote_ops.aggregate_frame_compact(
        fids[ok], lab[ok], weight[ok], len(tri), 7
    )
    return geo, match, ix, add.astype(np.float32), counts


def check_result(actual, ref):
    for name, v in actual.items():
        expected = ref[name]
        if name == "class_weight":
            if not np.allclose(v, expected, rtol=2e-6, atol=1e-7):
                raise ValueError(f"weight mismatch {np.max(abs(v - expected))}")
        elif not np.array_equal(v, expected):
            raise ValueError(f"different {name} at {(v != expected).sum()} locations")
    if not np.array_equal(actual["class_weight"].argmax(1), ref["direct_label_id"]):
        raise ValueError("new winner")


def tally(candidates):
    if (
        candidates.ndim != 2
        or candidates.shape[1] != 8
        or candidates.dtype.kind not in "iu"
        or np.any(candidates < 0)
        or candidates[:, 0].any()
    ):
        raise ValueError("expected per-class counts")
    top = candidates.max(axis=1)
    unique = ((candidates == top[:, None]).sum(1) == 1) & (top > 0)
    return np.where(unique, candidates.argmax(1), 0)


def run(root, coverage, selection, cache, sample, out, report):
    import building_instances as bi
    import cv2
    import gate3_vote as gv

    if out.exists() or report.exists():
        raise FileExistsError(out)
    cv2.setNumThreads(1)
    meta, g, t, reg, lab, ev = zs.verify(root, coverage)
    prod = digest(root / "product/manifest.json")
    plan = load_json(sample / "summary.json")
    if (
        plan["code"] != digest(Path(strata.__file__))
        or plan["product"] != prod
        or plan["projection"] != digest(sample / "projection_private.json")
    ):
        raise ValueError("changed sample")
    anchors = load_json(sample / "projection_private.json")["records"]
    ids = np.array([v["face"] for v in anchors])
    if (
        not len(ids)
        or len(np.unique(ids)) != len(ids)
        or ids.min() < 0
        or ids.max() >= meta["faces"]
    ):
        raise ValueError("invalid source faces")
    seg = root / "semantic/verified_seg"
    vote = root / "semantic/vote"
    path = vote / "A_04_mesh_attributes.npz"
    index = load_json(seg / "index.json")
    cams, token, _, receipts = setup(root, selection, cache)
    ref = load_json(root / "probe/probe.json")
    if (
        ref["binding"] != meta["binding"]
        or ref["selection"] != digest(selection)
        or ref["cache"] != token
        or meta["binding"]["frame_index"] != digest(seg / "index.json")
        or meta["binding"]["vote"] != digest(path)
        or gv.VOCAB_PROFILE != "macro7"
        or len(receipts) != len(cams)
        or any(c[0] % 5 == 0 for c in cams)
    ):
        raise ValueError("unbound evidence")
    cfg = load_json(vote / "run_meta.json")["config"]["gate3"]["vote"]
    for k in (
        "horizontal_classes",
        "vertical_classes",
        "horizontal_abs_nz_gt",
        "vertical_abs_nz_lt",
        "d0",
    ):
        if gv.VCFG[k] != cfg[k]:
            raise ValueError("different vote configuration")
    meta["vocab_sha256"] = index["vocab_sha256"]
    n = len(ids)
    actual = {
        k: np.zeros(n, int)
        for k in ("geometry_view_count", "visible_view_count", "valid_view_count")
    }
    actual["class_weight"] = np.zeros((n, 8), np.float32)
    actual["all_class_view_count"] = np.zeros((n, 8), int)
    with np.load(path) as d:
        if d["matched_view_count"].item() != len(cams):
            raise ValueError("different training frame count")
        if (
            d["vocab_sha256"].item() != index["vocab_sha256"]
            or list(d["classes"]) != meta["classes"][1:]
        ):
            raise ValueError("different vocabulary")
        expected = {
            k: d[k][ids]
            for k in (
                *actual.keys(),
                "direct_label_id",
                "label_id",
                "evidence_type",
                "smoothed",
            )
        }
        direct = d["direct_label_id"]
        weighted = d["class_weight"]
        class_counts = d["all_class_view_count"]
        raw = d["label_id"]
    with np.load(root / "product/faces.npz") as f:
        if not np.array_equal(raw, f["raw_label_id"]):
            raise ValueError("raw class mismatch")
        applied = f["label_id"][ids]
        stage = f["method"][ids]
    v, f, entry, _ = bi.load_mesh_entry(root / "bound/mesh_manifest.json", "A")
    if digest(Path(entry["path"])) != meta["binding"]["mesh"]:
        raise ValueError("mesh changed")
    rt = scene(v, f)
    tri = v[f[ids]]
    norm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nz = norm[:, 2] / np.linalg.norm(norm, axis=1)
    local = np.full(len(f) + 1, -1, np.int32)
    local[ids] = np.arange(len(ids))
    by_face = [[] for _ in ids]
    for step, cam in enumerate(cams, 1):
        if not step % 250:
            print("frames", step, flush=True)
        res = per_view(
            rt,
            cam,
            tri.astype(float),
            local,
            seg,
            receipts,
            index["config_sha256"],
            meta,
            nz,
        )
        if res is None:
            continue
        geo, match, ix, add, cnt = res
        actual["geometry_view_count"][geo] += 1
        actual["visible_view_count"][match] += 1
        actual["valid_view_count"][ix] += 1
        actual["class_weight"][ix] += add
        actual["all_class_view_count"][ix] += add > 0
        for i, vec, px in zip(ix, add, cnt, strict=True):
            by_face[i].append(dict(gi=cam[0], weights=vec.tolist(), pixels=int(px)))
    check_result(actual, expected)
    out.mkdir(parents=True)
    publish(out / "source_private.json", dict(rows=by_face))
    balance = tally(actual["all_class_view_count"])
    rows = []
    for i, (w, p) in enumerate(zip(plan["sample"], anchors, strict=True)):
        s = plan["strata"][w["group"] - 1]
        if p["id"] != w["ordinal"] or int(applied[i]) != s["label"]:
            raise ValueError("wrong order")
        rows.append(
            dict(
                ordinal=w["ordinal"],
                counts=actual["all_class_view_count"][i].tolist(),
                weights=actual["class_weight"][i].tolist(),
                plurality=int(balance[i]),
                direct=int(expected["direct_label_id"][i]),
                smooth_flag=bool(expected["smoothed"][i]),
                after_smoothing=int(expected["label_id"][i]),
                final=int(applied[i]),
                stage=meta["method"][stage[i]],
                views=int(actual["valid_view_count"][i]),
            )
        )
    zones = {}
    for key, m in (
        ("E", (reg & 1) > 0),
        ("EC", (reg & 3) == 3),
        ("outside", (reg & 3) == 1),
    ):
        z = t["face"][m & (lab == 5)]
        if (weighted[z].argmax(1) != direct[z]).any() or (raw[z] != 5).any():
            raise ValueError("soil history mismatch")
        zones[key] = dict(
            cells=len(z),
            direct=np.bincount(direct[z], minlength=8).tolist(),
            plurality=np.bincount(tally(class_counts[z]), minlength=8).tolist(),
            also_paving=int((class_counts[z, 2] > 0).sum()),
            more_paving=int((class_counts[z, 2] > class_counts[z, 5]).sum()),
        )
    data = dict(
        code=digest(Path(__file__)),
        engine=digest(Path(gv.__file__)),
        product=prod,
        sample=digest(sample / "summary.json"),
        selection=digest(selection),
        evidence=digest(path),
        frames=len(cams),
        split="train",
        source=digest(out / "source_private.json"),
        classes=meta["classes"],
        sampled=rows,
        bare_soil=zones,
        max_weight_difference=float(
            abs(actual["class_weight"] - expected["class_weight"]).max()
        ),
        note="Diagnostic replay at preselected sites. Match original geometry, labelled and valid frame counts, class view totals, weights and direct winners. A view can support multiple classes at different pixels. Plurality counts contributing frames per class, zero for a tie or no support. Direct means weighted winner before smoothing, not the observed evidence flag. No model edits or test images.",
    )
    publish(report, data)
    print("verified", n, zones["E"], data["max_weight_difference"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in "root coverage selection cache sample out report".split():
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
