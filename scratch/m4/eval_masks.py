"""Evaluation-only full-frame semantic consistency, not human ground truth.

Independent photo split. The same model family supplies pseudo-labels, so these
are reprojection checks only. Archive per-car silhouettes outside the training
format and never pass the results back into voting or object fitting.
"""

import argparse
from collections import Counter
from pathlib import Path
import time

import numpy as np
import cv2
from PIL import Image
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest
from scratch.m4 import evaluation


def compose(masks, shape):
    lab = np.zeros(shape, "u1")
    score = np.zeros(shape, "f")
    quality = np.zeros(shape, "f")
    priority = np.full(shape, -1, "i4")
    for mask, k, rank, sc, p in masks:
        if (
            mask.dtype != bool
            or mask.shape != shape
            or k < 1
            or k > 7
            or not np.isfinite([rank, sc, p]).all()
        ):
            raise ValueError("invalid class proposal")
        take = mask & ((priority < rank) | ((priority == rank) & (score < sc)))
        lab[take] = k
        priority[take] = rank
        score[take] = sc
        quality[take] = p
    return lab, score, quality


def detect(image, proc, model, sg):
    # Keep one phrase set per class. Full frame only, so no tile seam can influence the metric.
    boxes, labs, scores = [], [], []
    for name in sg.cls_list:
        txt = sg.PROMPTS[name] + " ."
        batch = proc(images=image, text=txt, return_tensors="pt", truncation=True)
        result = model(**batch)
        obj = proc.post_process_grounded_object_detection(
            result,
            input_ids=batch.input_ids,
            threshold=sg.THRESH[name],
            text_threshold=sg.TXT_TH,
            target_sizes=[(image.height, image.width)],
        )[0]
        for box, sc in zip(obj["boxes"].tolist(), obj["scores"].tolist()):
            boxes.append(box)
            labs.append(sg.CID[name])
            scores.append(float(sc))
    boxes, labs, scores = sg.dedup_boxes(boxes, labs, scores)
    count = Counter()
    for box, k, s in zip(boxes, labs, scores):
        if count[k] >= sg.MAX_PER_CLASS:
            continue
        yield box, k, s
        count[k] += 1
        if sum(count.values()) >= sg.MAX_BOXES:
            break


def label(item, models, sg):
    predictor, proc, model = models
    cam = item[0]
    img = evaluation.photo(item)
    w, h = cam[-1]
    ratio = min(1.0, sg.IMG_SIZE / max(w, h))
    shape = int(h * ratio), int(w * ratio)
    small = cv2.resize(img, shape[::-1], interpolation=cv2.INTER_AREA)
    del img
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    boxes = list(detect(Image.fromarray(rgb), proc, model, sg))
    if boxes:
        predictor.set_image(rgb)
    cars = []
    proposals = []

    def extract():
        for box, k, s in boxes:
            cls = sg.ID2LABEL[k]
            mask, p, _ = predictor.predict(
                box=np.asarray(box, "f"), multimask_output=False
            )
            m = mask[0] > 0
            prob = float(p[0])
            if not np.isfinite(prob) or m.mean() > sg.AREA_CAP[cls] or not m.any():
                continue
            if cls == "vehicle":
                cars.append(np.packbits(m, axis=1))
            proposals.append([k, s, prob, *box])
            yield m, k, sg.PRIORITY[cls], s, prob

    lab, score, quality = compose(extract(), shape)
    return dict(
        gi=cam[0],
        label=lab,
        confidence=score.astype("f2"),
        agreement=quality.astype("f2"),
        boxes=np.asarray(proposals, "f").reshape(-1, 7),
        vehicles=np.asarray(cars, np.uint8).reshape(-1, shape[0], (shape[1] + 7) // 8),
    )


def load_models(sg, folder, threads):
    import torch
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    cv2.setNumThreads(1)
    torch.set_num_threads(threads)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        folder, local_files_only=True, use_safetensors=True
    ).eval()
    proc = AutoProcessor.from_pretrained(folder, local_files_only=True)
    sam = SAM2ImagePredictor(
        build_sam2(sg.PROJECT["sam2_cfg"], sg.PROJECT["sam2_ckpt"], device="cpu")
    )
    return sam, proc, model


def check(arrays, k):
    label = arrays["label"]
    boxes = arrays["boxes"]
    n = int((boxes[:, 0] == 7).sum())
    h, w = label.shape
    if (
        arrays["gi"].item() != k
        or k % 5 != 0
        or label.dtype != np.uint8
        or label.max() > 7
        or boxes.shape[1] != 7
        or arrays["vehicles"].shape != (n, h, (w + 7) // 8)
        or any(
            arrays[p].shape != label.shape or not np.isfinite(arrays[p]).all()
            for p in ("confidence", "agreement")
        )
        or not np.isfinite(boxes).all()
    ):
        raise ValueError("invalid evaluation arrays")
    return n


def run(
    frozen, selection, views, out, split, weights, threads, lock=None, expected=None
):
    import gate3_segment as sg
    import torch
    import transformers

    if sg.VOCAB_PROFILE != "macro7" or len(sg.CLASSES) != 7:
        raise ValueError("wrong vocabulary")
    items = evaluation.load(frozen, selection, views, split, lock, expected)
    out.mkdir(parents=True, exist_ok=True)
    cfg = dict(
        backend="cpu_fp32_full_frame",
        split=split,
        lock=expected,
        views=digest(views / "views.json"),
        vocabulary=sg.TABLE.digest,
        implementation=digest(Path(__file__)),
        reader=digest(Path(evaluation.__file__)),
        framework=dict(
            torch=str(torch.__version__), transformers=transformers.__version__
        ),
        models={
            f.name: digest(f)
            for f in [*sorted(weights.glob("*")), Path(sg.PROJECT["sam2_ckpt"])]
            if f.is_file()
        },
        sam_config=sg.PROJECT["sam2_cfg"],
        resolution=sg.IMG_SIZE,
        max_boxes=sg.MAX_BOXES,
        max_per_class=sg.MAX_PER_CLASS,
        classes=sg.CLASSES,
        config_sha=digest(Path(sg.__file__)),
        text_threshold=sg.TXT_TH,
        threads=threads,
    )
    binding = out / "binding.json"
    if binding.exists() and load_json(binding) != cfg:
        raise ValueError("changed evaluator")
    publish(binding, cfg)
    h = digest(binding)
    start = time.monotonic()
    receipts = []
    models = load_models(sg, weights, threads)
    print("ready", len(items), split, round(time.monotonic() - start, 1))
    with torch.inference_mode():
        for i, (gi, item) in enumerate(items.items(), 1):
            tag = out / f"evaluation_{gi}.json"
            fp = out / f"evaluation_{gi}.npz"
            if tag.exists():
                row = load_json(tag)
                if (
                    row["binding"] != h
                    or row["gi"] != gi
                    or row["source"] != item[2]
                    or row["sha"] != digest(fp)
                ):
                    raise ValueError("drift in label cache")
            else:
                before = time.monotonic()
                record = label(item, models, sg)
                np.savez_compressed(fp, **record)
                with np.load(fp) as z:
                    n = check(z, gi)
                row = dict(
                    binding=h,
                    source=item[2],
                    gi=gi,
                    sha=digest(fp),
                    cars=n,
                    seconds=time.monotonic() - before,
                )
                publish(tag, row)
            receipts.append(row)
            print(
                i,
                len(items),
                gi,
                row["cars"],
                round(row["seconds"], 1),
                round(time.monotonic() - start, 1),
            )
    publish(
        out / "evaluation.json",
        dict(
            binding=h,
            receipts=receipts,
            total_cars=sum(r["cars"] for r in receipts),
            note="Machine proposals per image, not unique vehicles. For evaluation only.",
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    evaluation.arguments(ap)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=5)
    run(**vars(ap.parse_args()))
