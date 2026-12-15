"""Check ambiguous coarse labels using multiscale TRAIN photos only.

Crops are centred on the first visible original triangle. A block does not
extend over holes or another 4-connected patch. No category, mesh, RF input,
instance number or split is changed by this experiment.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from scratch.m3.photo_surface import cameras, project
from scratch.m3.qa import scene_bundle, surface_pairs, zone_summary
from scratch.m3.refine.appearance import bound_image
from scratch.m3.refine.geometry import scene
from scratch.m3.refine.terrain_grid import xy_of
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest


def blocks(mask, side):
    if (
        mask.ndim != 2
        or mask.dtype != bool
        or not mask.any()
        or not np.isfinite(side)
        or side < 1
        or side != int(side)
    ):
        raise ValueError("invalid block mask")
    parts, _ = ndi.label(mask)
    y, x = np.where(mask)
    keys = np.stack([parts[mask], y // int(side), x // int(side)], axis=1)
    _, index = np.unique(keys, axis=0, return_inverse=True)
    index = index.ravel()
    mass = np.bincount(index)

    def distance(a):
        return (a - (np.bincount(index, weights=a) / mass)[index]) ** 2

    order = np.lexsort((distance(y) + distance(x), index))
    centre = order[np.r_[True, np.diff(index[order]) != 0]]
    if not np.array_equal(index[centre], np.arange(len(mass))):
        raise ValueError("incomplete slots")
    return index, centre


def diverse(rows, degree, limit):
    if not (0 < degree < 180 and limit >= 1) or len(set(r[1] for r in rows)) != len(
        rows
    ):
        raise ValueError("invalid view selection")
    keep = []
    for row in sorted(rows, key=lambda r: (-r[0], r[1])):
        if (
            row[1] % 5 == 0
            or not np.isfinite(row[0])
            or not np.isclose(np.linalg.norm(row[2]), 1)
        ):
            raise ValueError("invalid training direction")
        if any(float(k[2] @ row[2]) > np.cos(np.radians(degree)) for k in keep):
            continue
        keep.append(row)
        if len(keep) == limit:
            break
    return keep


def sightlines(xyz, ids, normal, cams, rt, opt):
    rows = [[] for _ in ids]
    half = max(opt["windows_m"]) / 2
    for cam in cams:
        gi, _, c, _, K, _, wh = cam
        if gi % 5 == 0:
            raise ValueError("foreign camera")
        uv, ok = project(xyz, cam)
        ix = np.flatnonzero(ok)
        if not ix.size:
            continue
        d = xyz[ix] - c
        distance = np.linalg.norm(d, axis=1)
        u = d / distance[:, None]
        cosine = np.abs((normal[ix] * u).sum(1))
        mpp = distance / np.diag(K)[:2].mean()
        margin = np.minimum(uv[ix], wh - 1 - uv[ix]).min(1)
        viable = (
            (cosine >= opt["min_cosine"])
            & (mpp <= opt["max_mpp"])
            & (margin >= np.ceil(half / mpp) + 1)
        )
        if not viable.any():
            continue
        rays = np.column_stack([np.broadcast_to(c, u[viable].shape), u[viable]])
        hits = rt.cast_rays(np.ascontiguousarray(rays, np.float32), nthreads=1)
        valid = (hits["primitive_ids"].numpy() == ids[ix[viable]]) & (
            np.abs(hits["t_hit"].numpy() - distance[viable]) < 0.01
        )
        for j in np.flatnonzero(viable)[valid]:
            k = ix[j]
            rows[k].append(
                (float(cosine[j] / mpp[j]), gi, u[j], uv[k].tolist(), float(mpp[j]))
            )
    return [diverse(r, opt["min_angle"], opt["max_views"]) for r in rows]


def bind(root, coverage, selection, options, cache):
    import building_instances as bi
    from common import load_config

    doc, g, t, reg, lab, _ = zone_summary.verify(root, coverage)
    opt = load_json(options)
    names = doc["classes"][1:]
    if (
        set(opt["classes"]) != set(names)
        or opt["target"] not in names
        or len(set(len(x) for x in opt["classes"].values())) != 1
        or len(opt["windows_m"]) < 2
        or min(opt["windows_m"]) <= 0
    ):
        raise ValueError("incomplete prompt set")
    mask = (lab == doc["classes"].index(opt["target"])) & ((reg & 1) > 0)
    index, centre = blocks(mask, opt["spacing_m"] / g["step"])
    flat = np.flatnonzero(mask)
    xyz = np.column_stack((xy_of(flat[centre], g), t["top"][mask][centre]))
    ids = t["face"][mask][centre]
    v, f, entry, _ = bi.load_mesh_entry(root / "bound/mesh_manifest.json", "A")
    if doc["binding"]["mesh"] != digest(Path(entry["path"])) or np.any(ids < 0):
        raise ValueError("invalid source")
    normal = surface_pairs.check_xyz(v[f[ids]].astype(float), xyz)
    folder = root / "semantic"
    scene_bundle.frame_table(selection, folder)
    cfg = load_config()["project"]
    poses = Path(cfg["stage1_sem"]) / "gate3/poses_local.json"
    with selection.open(encoding="utf-8-sig") as src:
        cams = list(cameras(csv.DictReader(src), load_json(poses)["A"]))
    seg = folder / "verified_seg"
    index_file = seg / "index.json"
    ref = load_json(root / "probe/probe.json")
    joined = load_json(cache / "binding.json")
    if (
        ref["binding"] != doc["binding"]
        or ref["cache"] != digest(cache / "binding.json")
        or ref["selection"] != digest(selection)
        or joined["split"] != "train"
        or joined["index"] != digest(index_file)
        or joined["poses"] != digest(poses)
        or doc["binding"]["frame_index"] != digest(index_file)
    ):
        raise ValueError("pose drift")
    inputs = dict(
        code=digest(Path(__file__)),
        product=digest(root / "product/manifest.json"),
        options=digest(options),
        selection=digest(selection),
        poses=digest(poses),
        index=digest(index_file),
        split="train",
        frames=len(cams),
    )
    views = sightlines(xyz, ids, normal, cams, scene(v, f), opt)
    return (
        inputs,
        opt,
        names,
        Path(cfg["photo_root"]),
        seg,
        load_json(index_file)["receipts"],
        {c[0]: c for c in cams},
        flat,
        index,
        centre,
        views,
    )


def agree(predictions, minimum, fraction, nclass):
    """Require a common winner at both scales, then vote over ALL distinct views."""
    if (
        predictions.ndim != 2
        or predictions.shape[1] < 2
        or predictions.dtype.kind not in "iu"
        or np.any((predictions < 1) | (predictions > nclass))
        or not 0.5 < fraction <= 1
        or minimum < 2
    ):
        raise ValueError("invalid context predictions")
    same = np.all(predictions == predictions[:, :1], axis=1)
    counts = np.bincount(predictions[same, 0], minlength=nclass + 1)
    label = int(np.argmax(counts))
    return (
        label
        if counts[label] >= minimum and counts[label] >= fraction * len(predictions)
        else 0
    )


def images(views, cams, seg, receipts, photos, windows):
    import cv2

    todo = defaultdict(list)
    for block, rows in enumerate(views):
        for view, (_, gi, _, uv, mpp) in enumerate(rows):
            todo[gi].append((block, view, uv, mpp))
    for gi, group in sorted(todo.items()):
        cam = cams[gi]
        img = bound_image(photos, seg, receipts, cam, 1)
        for block, view, uv, mpp in group:
            x, y = np.rint(uv).astype(int)
            for scale, width in enumerate(windows):
                r = int(np.ceil(width / (2 * mpp)))
                crop = img[y - r : y + r, x - r : x + r]
                if crop.shape[:2] != (2 * r, 2 * r):
                    raise ValueError("cropped outside image")
                yield (
                    (block, view, scale),
                    cv2.cvtColor(
                        cv2.resize(
                            crop,
                            (336, 336),
                            interpolation=cv2.INTER_AREA
                            if r >= 168
                            else cv2.INTER_LINEAR,
                        ),
                        cv2.COLOR_BGR2RGB,
                    ),
                )


def predict(iterator, names, opt, params, weights, device):
    import torch
    from transformers import ChineseCLIPConfig, ChineseCLIPModel, ChineseCLIPProcessor

    torch.set_num_threads(3)
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.48)
    binding = {
        p.name: digest(p)
        for p in (
            params / "vocab.txt",
            params / "config.json",
            params / "preprocessor_config.json",
            weights / "model.safetensors",
        )
    }
    if binding["model.safetensors"] != opt["weights_sha"]:
        raise ValueError("unexpected weight file")
    cfg = ChineseCLIPConfig.from_pretrained(params, local_files_only=True)
    model = (
        ChineseCLIPModel.from_pretrained(
            weights, config=cfg, local_files_only=True, use_safetensors=True
        )
        .to(device)
        .eval()
    )
    processor = ChineseCLIPProcessor.from_pretrained(
        params, local_files_only=True, use_fast=False
    )
    prompts = [line for k in names for line in opt["classes"][k]]
    seen = set()
    index = []
    logits = []
    with torch.inference_mode():
        words = processor(text=prompts, return_tensors="pt", padding=True).to(device)
        text = model.text_projection(model.text_model(**words)[0][:, 0])
        text = torch.nn.functional.normalize(text, dim=-1)
        scale = model.logit_scale.exp()
        from itertools import islice

        while batch := list(islice(iterator, opt["batch"])):
            x = processor(images=[p[1] for p in batch], return_tensors="pt").to(device)
            features = torch.nn.functional.normalize(
                model.get_image_features(**x), dim=-1
            )
            raw = features @ text.T * scale
            if not index and not torch.allclose(
                model(**x, **words).logits_per_image, raw, atol=0.0002, rtol=0
            ):
                raise ValueError("multiscale encoder failed logit check")
            row = raw.reshape(len(batch), len(names), -1).mean(2).cpu().numpy()
            if not np.isfinite(row).all():
                raise ValueError("invalid scores")
            for (key, _), scores in zip(batch, row, strict=True):
                if key in seen:
                    raise ValueError("duplicate crop")
                index.append(key)
                seen.add(key)
                logits.append(scores)
            if len(index) % (opt["batch"] * 40) == 0:
                print("encoded", len(index), flush=True)
    return binding, np.array(index, int), np.array(logits, float)


def votes(keys, scores, counts, opt, nclass):
    scales = len(opt["windows_m"])
    needed = int(sum(counts) * scales)
    if (
        min(counts) < 0
        or len(keys) != needed
        or keys.shape != (needed, 3)
        or keys.dtype.kind not in "iu"
        or scores.shape != (needed, nclass)
        or not np.isfinite(scores).all()
    ):
        raise ValueError("unbound scores")
    pred = [np.zeros((n, scales), int) for n in counts]
    for (b, v, k), row in zip(keys, scores, strict=True):
        if (
            not (0 <= b < len(pred) and 0 <= v < counts[b] and 0 <= k < scales)
            or pred[b][v, k]
        ):
            raise ValueError("invalid crop index")
        if np.count_nonzero(row == row.max()) != 1:
            raise ValueError("tied prediction")
        pred[b][v, k] = row.argmax() + 1
    return np.array(
        [agree(p, opt["min_views"], opt["min_agreement"], nclass) for p in pred],
        np.uint8,
    )


def run(root, coverage, selection, options, cache, params, weights, dest, device):
    import cv2

    if dest.exists():
        raise FileExistsError(dest)
    cv2.setNumThreads(1)
    binding, opt, names, photos, seg, receipts, cams, flat, index, centre, views = bind(
        root, coverage, selection, options, cache
    )
    counts = np.array([len(v) for v in views])
    print(
        "locations",
        len(index),
        "blocks",
        len(views),
        "sightlines",
        counts.sum(),
        flush=True,
    )
    media = images(views, cams, seg, receipts, photos, opt["windows_m"])
    files, keys, scores = predict(media, names, opt, params, weights, device)
    labels = votes(keys, scores, counts, opt, len(names))
    if binding["code"] != digest(Path(__file__)) or binding["options"] != digest(
        options
    ):
        raise ValueError("method changed during measurement")
    dest.mkdir(parents=True)
    f = dest / "scores_private.npz"
    np.savez_compressed(
        f,
        flat=flat,
        index=index,
        centre=centre,
        keys=keys,
        scores=scores,
        counts=counts,
        labels=labels,
    )
    p = dest / "sources_private.json"
    publish(
        p, dict(views=[[[gi, pos, mpp] for _, gi, _, pos, mpp in v] for v in views])
    )
    report = dict(
        inputs=binding,
        classes=["unresolved", *names],
        device=device,
        parameters=files,
        scores=digest(f),
        sources=digest(p),
        sites=len(centre),
        windows_m=opt["windows_m"],
        images=len(keys),
        by_views=np.bincount(counts, minlength=opt["max_views"] + 1).tolist(),
        grid_votes=np.bincount(labels[index], minlength=len(names) + 1).tolist(),
        note="Train-only multiscale crop agreement. Zero means insufficient evidence and does not change the original class. One sightline can count only once. No scene edits.",
    )
    publish(dest / "summary.json", report)
    print(report["by_views"], report["grid_votes"], flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    for key in "root coverage selection options cache params weights dest".split():
        a.add_argument(key, type=Path)
    a.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    run(**vars(a.parse_args()))
