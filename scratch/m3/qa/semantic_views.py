"""Compare original training masks, held-out photos and first-hit surface labels.

No editing, relabelling or completion. ID zero and unhit pixels are distinct.
Never draw a raw mask for a held-out view. Presentation colours are separate
from the official class table and never consumed by the voting pipeline.
"""

import argparse
from pathlib import Path
import numpy as np
import cv2
from scratch.m3.qa import instance_scene
from scratch.m3.refine import appearance, geometry
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest
from scratch.m4 import evaluation, holdout
from scratch.m4.vehicle import tracks


def image_mask(folder, gi, rec, classes):
    path = folder / "A" / f"seg_{gi}.npz"
    if gi % 5 == 0 or rec["global_index"] != gi or digest(path) != rec["npz_sha256"]:
        raise ValueError("changed training mask")
    with np.load(path) as z:
        label = z["label_map"]
        if (
            z["classes"].tolist() != classes
            or z["image"].item() != rec["image"]
            or z["source_sha256"].item() != rec["source_sha256"]
            or z["vocab_sha256"].item() != rec["vocab_sha256"]
            or z["global_index"].item() != gi
            or label.ndim != 2
            or label.dtype != np.uint8
            or label.max() > len(classes)
        ):
            raise ValueError("detached raw mask")
        return label


def first_hits(scene, shape, cam):
    h, w = shape
    out = np.empty((h, w), np.int32)
    for top in range(0, h, 128):
        rows = slice(top, min(h, top + 128))
        y, x = np.indices((rows.stop - top, w))
        pix = np.column_stack([x.ravel(), y.ravel() + top])
        rays = holdout.rays_for(pix, shape, cam)
        face, _ = holdout.cast(scene, rays)
        out[rows] = face.reshape(y.shape)
    return out


def colors(codes, color, valid, empty):
    if (
        len(codes.shape) != 2
        or codes.shape != valid.shape
        or valid.dtype != bool
        or np.any((codes[valid] < 0) | (codes[valid] >= len(color)))
    ):
        raise ValueError("bad display classes")
    dest = np.full((*valid.shape, 3), empty, np.uint8)
    dest[valid] = color[codes[valid]]
    return dest


def channels(face, q, instances, opt):
    keep = face >= 0
    label = q["label_id"]
    if np.any(face < -1) or np.any(face >= len(label)):
        raise ValueError("source ID outside the mesh")
    gray = list(bytes.fromhex(opt["empty"]))
    raw = label[face]
    ev = q["evidence_type"][face]

    def palette(key):
        return np.array([list(bytes.fromhex(t)) for t in opt[key]], np.uint8)

    layers = {
        "semantic": colors(raw, palette("semantic"), keep, gray),
        "evidence": colors(ev, palette("evidence"), keep, gray),
        "instance": colors(face, instances, keep, gray),
    }
    counts = dict(
        labels=np.bincount(raw[keep], minlength=8).tolist(),
        uncovered=int((~keep).sum()),
        evidence=np.bincount(ev[keep], minlength=3).tolist(),
        pixels=keep.size,
    )
    if sum(counts["labels"]) + counts["uncovered"] != keep.size:
        raise ValueError("visibility accounting")
    return layers, counts


def run(root, table, frozen, selection, views, out, train, val, width):
    from common import load_config

    cv2.setNumThreads(2)
    opt = instance_scene.options()
    v, f, q, source = instance_scene.load_product(root)
    if width % 3 or not 360 <= width <= 3000:
        raise ValueError("invalid display size")
    instances = instance_scene.palette(instance_scene.grouping(q), opt)
    classes = load_json(root / "product/manifest.json")["classes"][1:]
    cams, poses, seg = tracks.table_for(root, table)
    photos = Path(load_config()["project"]["photo_root"])
    receipts = load_json(seg / "index.json")["receipts"]
    items = evaluation.load(frozen, selection, views, "val")
    if (
        not train
        and not val
        or not set(train) <= set(cams)
        or not set(val) <= set(items)
        or len(set(train + val)) != len(train) + len(val)
    ):
        raise ValueError("missing, duplicate or cross-split photo")
    out.mkdir(exist_ok=False, parents=True)
    # The packed PLY header need not align floats for the renderer.
    scene = geometry.scene(np.array(v, dtype="f", order="C", copy=True), f)
    results = []
    for gi in train + val:
        is_val = gi in val
        if is_val:
            cam = items[gi][0]
            photo = evaluation.photo(items[gi], 2)
            photo_sha = items[gi][2]
        else:
            cam = cams[gi]
            photo = appearance.bound_image(photos, seg, receipts, cam, 2)
            rec = load_json(seg / "A" / f"seg_{gi}.done.json")
            photo_sha = rec["source_sha256"]
            mask = image_mask(seg, gi, rec, classes)
        h = round(cam[-1][1] * width / cam[-1][0])
        rgb = cv2.resize(photo, (width, h), interpolation=cv2.INTER_AREA)[
            :, :, ::-1
        ].copy()
        face = first_hits(scene, (h, width), cam)
        layers, counts = channels(face, q, instances, opt)
        if not is_val:
            raw = cv2.resize(mask, (width, h), interpolation=cv2.INTER_NEAREST_EXACT)
            pal = np.array([list(bytes.fromhex(c)) for c in opt["semantic"]], np.uint8)
            layers["single"] = pal[raw]
            counts["single"] = np.bincount(raw.ravel(), minlength=8).tolist()
        overlay = cv2.addWeighted(rgb, 0.42, layers["semantic"], 0.58, 0)
        overlay[face < 0] = layers["semantic"][face < 0]
        layers.update(photo=rgb, overlay=overlay)
        files = {}
        for key, a in layers.items():
            path = out / (
                f"{gi}_{key}" + (".jpg" if key in ("photo", "overlay") else ".png")
            )
            if not cv2.imwrite(
                str(path),
                a[:, :, ::-1],
                [cv2.IMWRITE_JPEG_QUALITY, 95, cv2.IMWRITE_PNG_COMPRESSION, 3],
            ):
                raise OSError(path)
            files[path.name] = digest(path)
        results.append(
            dict(
                gi=gi,
                split="val" if is_val else "train",
                source=photo_sha,
                outputs=files,
                counts=counts,
                shape=[h, width],
            )
        )
        print(
            gi,
            "train" if not is_val else "val",
            counts["evidence"],
            counts["uncovered"],
            flush=True,
        )
    publish(
        out / "comparison.json",
        dict(
            manifest=source,
            code=digest(Path(__file__)),
            poses=poses,
            training=digest(table),
            views=digest(views / "views.json"),
            images=results,
            classes=classes,
            palette=opt,
            note="First-hit projective display only. Unknown and uncovered are distinct. Selected examples do not estimate accuracy.",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "table", "frozen", "selection", "views", "out"):
        p.add_argument(arg, type=Path)
    for key in ("train", "val"):
        p.add_argument("--" + key, nargs="+", type=int, default=[])
    p.add_argument("--width", type=int, default=1620)
    run(**vars(p.parse_args()))
