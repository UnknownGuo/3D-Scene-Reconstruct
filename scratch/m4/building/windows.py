"""Propose possible window extents independently in each training sector.

These bounding boxes do not infer the material of the surface. Evidence from
the best-pixel composite is diagnostic and cannot vote a second time. Empty
or occluded sectors are never inpainted from adjacent photographs.
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest
from scratch.m4.building import facade


def bounds(boxes, scores, known, wall, step, opt):
    h, w = known.shape
    if (
        known.dtype != bool
        or wall.dtype != bool
        or wall.shape != known.shape
        or step <= 0
        or len(scores) != len(boxes)
        or not np.isfinite(boxes).all()
        or not np.isfinite(scores).all()
    ):
        raise ValueError("bad window proposals")
    kept = []
    for i in np.argsort(-np.asarray(scores), kind="stable"):
        x, y, r, b = np.rint(boxes[i]).astype(int)
        x, r = np.clip([x, r], 0, w)
        y, b = np.clip([y, b], 0, h)
        if (
            min(r - x, b - y) * step < opt["min_side_m"]
            or max(r - x, b - y) * step > opt["max_side_m"]
            or scores[i] < opt["box_min"]
        ):
            continue
        m = known[y:b, x:r].mean()
        t = wall[y:b, x:r].mean()
        if m < opt["known_min"] or t < opt["vertical_min"]:
            continue
        area = (r - x) * (b - y)
        overlaps = []
        for other in kept:
            l0, t0, r0, b0 = other["box"]
            inter = max(0, min(r0, r) - max(x, l0)) * max(0, min(b0, b) - max(y, t0))
            overlaps.append(inter / (area + (b0 - t0) * (r0 - l0) - inter))
        if max(overlaps, default=0) > opt["nms"]:
            continue
        kept.append(
            dict(
                box=list(map(int, (x, y, r, b))),
                score=float(scores[i]),
                seen=float(m),
                vertical=float(t),
            )
        )
    return kept


def read(folder, i):
    p = folder / "photos"
    data = load_json(p / "facades.json")
    report = data["sides"][i]
    path = p / f"side_{i}.npz"
    if (
        report["index"] != i
        or data["code"] != digest(Path(facade.__file__))
        or data["survey"] != digest(folder / "survey.json")
        or digest(path) != report["sha256"]
    ):
        raise ValueError("changed ortho data")
    with np.load(path) as a:
        z = dict(a)
    if np.any((z["sector_gi"] >= 0) & (z["sector_gi"] % 5 == 0)) or np.any(
        (z["gi"] >= 0) & (z["gi"] % 5 == 0)
    ):
        raise ValueError("non-train colours")
    return z, report


def propose(bgr, known, wall, model, proc, step, opt):
    support = int((known & wall).sum())
    if support < opt["min_direction_cells"]:
        return dict(status="insufficient", support=support, windows=[])
    pix = bgr.copy()
    pix[~known] = 0
    im = Image.fromarray(cv2.cvtColor(pix, cv2.COLOR_BGR2RGB))
    batch = proc(images=im, text=opt["query"], return_tensors="pt", truncation=True)
    pred = proc.post_process_grounded_object_detection(
        model(**batch),
        input_ids=batch.input_ids,
        threshold=opt["box_min"],
        text_threshold=opt["text_min"],
        target_sizes=[known.shape],
    )[0]
    boxes = pred["boxes"].numpy()
    scores = pred["scores"].numpy()
    result = bounds(boxes, scores, known, wall, step, opt)
    return dict(status="complete", support=support, raw=len(scores), windows=result)


def run(folder, options, weights, out, threads):
    import torch
    import transformers
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

    cv2.setNumThreads(1)
    torch.set_num_threads(threads)
    opt = load_json(options)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        weights, local_files_only=True, use_safetensors=True
    ).eval()
    proc = AutoProcessor.from_pretrained(weights, local_files_only=True)
    out.mkdir(exist_ok=False, parents=True)
    start = time.monotonic()
    results = []
    with torch.inference_mode():
        for i in range(4):
            z, meta = read(folder, i)
            direction = []
            for k in range(-1, z["sector_gi"].shape[-1]):
                bgr, known = (
                    (z["bgr"], z["gi"] >= 0)
                    if k < 0
                    else (z["sector_bgr"][:, :, k], z["sector_gi"][:, :, k] >= 0)
                )
                d = propose(bgr, known, z["candidate"], model, proc, meta["step"], opt)
                d["sector"] = k
                direction.append(d)
                print(
                    "side",
                    i,
                    "sector",
                    k,
                    d["support"],
                    d.get("raw"),
                    len(d["windows"]),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
            rec = dict(side=i, source=meta["sha256"], views=direction)
            publish(out / f"side_{i}.json", rec)
            results.append(rec)
    data = dict(
        options=opt,
        facades=digest(folder / "photos/facades.json"),
        code=digest(Path(__file__)),
        runtime_s=time.monotonic() - start,
        weights={p.name: digest(p) for p in weights.glob("*") if p.is_file()},
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        sides=results,
    )
    publish(out / "boxes.json", data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "options", "weights", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--threads", type=int, default=3)
    run(**vars(p.parse_args()))
