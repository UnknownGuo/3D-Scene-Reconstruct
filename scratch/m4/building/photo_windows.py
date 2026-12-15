"""Propose masks on original perspective views; no cross-view mosaics or geometry edits."""

import argparse
from pathlib import Path
import time
import cv2
import numpy as np
from PIL import Image

from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest
from scratch.m4 import eval_masks
from scratch.m4.building import photo_panels


def candidates(result, shape, pixels, opt):
    h, w = shape
    xy = np.floor(pixels).astype(int)
    if ((xy < 0) | (xy >= [w, h])).any():
        raise ValueError("unregistered window input")
    hits = np.zeros(shape, "u1")
    hits[xy[:, 1], xy[:, 0]] = 1
    integral = cv2.integral(hits)
    boxes = result["boxes"].tolist()
    scores = result["scores"].tolist()
    selected = []
    for i in np.argsort(-np.asarray(scores), kind="stable"):
        x, y, r, b = np.rint(boxes[i]).astype(int)
        x, r = np.clip([x, r], 0, w)
        y, b = np.clip([y, b], 0, h)
        if (
            min(r - x, b - y) < opt["side_min_px"]
            or max(r - x, b - y) > max(shape) * opt["side_max_fraction"]
        ):
            continue
        if (integral[b, r] + integral[y, x] - integral[y, r] - integral[b, x]) <= 0:
            continue
        overlap = 0.0
        for a, c, u, v, s in selected:
            area = max(0, min(r, u) - max(x, a)) * max(0, min(b, v) - max(y, c))
            overlap = max(
                overlap, area / ((u - a) * (v - c) + (r - x) * (b - y) - area)
            )
        if overlap <= opt["nms"]:
            selected.append([int(x), int(y), int(r), int(b), float(scores[i])])
    return selected


def update(pixels, quality, score, mask, box, conf, opt):
    x, y, r, b, p = box
    inside = mask[y:b, x:r]
    if (
        not np.isfinite(conf)
        or conf < opt["quality_min"]
        or not inside.any()
        or inside.mean() < opt["fill_min"]
        or inside.sum() < mask.sum() * opt["inside_min"]
    ):
        return False
    region = pixels[y:b, x:r]
    better = inside & (region < conf * p)
    region[better] = conf * p
    quality[y:b, x:r][better] = conf
    score[y:b, x:r][better] = p
    return True


def process(data, photo, models, opt):
    sam, proc, model = models
    shape = photo.shape[:2]
    rgb = cv2.cvtColor(photo, cv2.COLOR_BGR2RGB)
    inputs = proc(
        images=Image.fromarray(rgb),
        text=opt["query"],
        return_tensors="pt",
        truncation=True,
    )
    result = proc.post_process_grounded_object_detection(
        model(**inputs),
        input_ids=inputs.input_ids,
        threshold=opt["threshold"],
        text_threshold=opt["text_threshold"],
        target_sizes=[shape],
    )[0]
    chosen = candidates(result, shape, data["uv"][data["valid"]], opt)
    combo, quality, score = np.zeros((3, *shape), "f")
    if chosen:
        sam.set_image(rgb)
    details = []
    for j in range(0, len(chosen), opt["box_batch"]):
        batch = chosen[j : j + opt["box_batch"]]
        proposals = np.array(batch, "f")[:, :4]
        masks, conf, _ = sam.predict(box=proposals, multimask_output=False)
        for box, mask, q in zip(
            batch, masks.reshape(-1, *shape), conf.ravel(), strict=True
        ):
            ok = update(combo, quality, score, mask > 0, box, float(q), opt)
            details.append([*box, float(q), ok])
    return dict(
        score=score.astype("f2"),
        quality=quality.astype("f2"),
        proposals=np.array(details, "f").reshape(-1, 7),
    )


def run(folder, options, weights, out, threads):
    import torch
    import transformers
    import gate3_segment as sg

    panels = folder / "registered"
    data = load_json(panels / "panels.json")
    if data["code"] != digest(Path(photo_panels.__file__)) or data["survey"] != digest(
        folder / "survey.json"
    ):
        raise ValueError("source changed")
    opt = load_json(options)
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(
        options=opt,
        panels=digest(panels / "panels.json"),
        code=digest(Path(__file__)),
        inference=digest(Path(eval_masks.__file__)),
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        models={
            p.name: digest(p)
            for p in [*weights.glob("*"), Path(sg.PROJECT["sam2_ckpt"])]
            if p.is_file()
        },
        sam_config=sg.PROJECT["sam2_cfg"],
        threads=threads,
    )
    ref = out / "binding.json"
    if ref.exists() and load_json(ref) != meta:
        raise ValueError("incompatible partial run")
    publish(ref, meta)
    start = time.monotonic()
    models = eval_masks.load_models(sg, weights, threads)
    results = []
    with torch.inference_mode():
        for row in data["views"]:
            gi = row["gi"]
            source = panels / f"v{gi}.npz"
            photo = source.with_suffix(".png")
            q = out / source.name
            ledger = q.with_suffix(".json")
            if (
                gi % 5 == 0
                or digest(source) != row["sha256"]
                or digest(photo) != row["photo"]
            ):
                raise ValueError("not a registered training image")
            if ledger.exists():
                d = load_json(ledger)
                if (
                    d["gi"] != gi
                    or d["sha256"] != digest(q)
                    or d["binding"] != digest(ref)
                ):
                    raise ValueError("different partial result")
            else:
                t = time.monotonic()
                with np.load(source) as z:
                    res = process(z, cv2.imread(str(photo)), models, opt)
                if any(not np.isfinite(v).all() for v in res.values()):
                    raise ValueError("invalid model output")
                np.savez_compressed(q, **res)
                d = dict(
                    gi=gi,
                    binding=digest(ref),
                    sha256=digest(q),
                    detected=len(res["proposals"]),
                    supported=int(res["proposals"][:, -1].sum()),
                    elapsed=time.monotonic() - t,
                )
                publish(ledger, d)
            results.append(d)
            print(
                gi,
                d["detected"],
                d["supported"],
                round(d["elapsed"], 1),
                round(time.monotonic() - start, 1),
                flush=True,
            )
    publish(out / "masks.json", dict(binding=meta, views=results))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "options", "weights", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--threads", type=int, default=3)
    run(**vars(p.parse_args()))
