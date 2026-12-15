"""Direction- and colour-invariant DINOv3 descriptors for bound vehicle proposals."""

from pathlib import Path
import argparse
import time
import cv2
import numpy as np
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest
from scratch.m4.vehicle.recognize import image


def aligned(rgb, hull, sz):
    """Rotate on an object-centred square so the width of the crop cannot be a class label."""
    rect = cv2.minAreaRect(np.asarray(hull, "f"))
    (x, y), (w, h), angle = rect
    if min(w, h) < 1 or not np.isfinite([x, y, w, h, angle]).all():
        raise ValueError("invalid foreground")
    if w < h:
        angle += 90
    m = cv2.getRotationMatrix2D((x, y), angle, 0.86 * sz / max(w, h))
    m[:, 2] += np.array([sz * 0.5 - x, sz * 0.5 - y])
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    box = np.zeros_like(g)
    cv2.fillConvexPoly(box, np.rint(hull).astype("i4"), 255)
    mask = cv2.GaussianBlur(box, (0, 0), max(1.0, max(w, h) * 0.022)) / 255.0
    smooth = np.rint(g * mask + 127 * (1 - mask)).astype(np.uint8)
    v = cv2.warpAffine(smooth, m, (sz, sz), flags=cv2.INTER_LINEAR, borderValue=127)
    return np.stack([v, v[::-1, ::-1]])


def batch_tensor(rows, crops, views, size):
    data = []
    for e in rows:
        im = np.asarray(image(crops, e))
        v = views[e["index"]]
        if (v["gi"], v["box_id"]) != (e["gi"], e["box_id"]):
            raise ValueError("changed view index")
        x, y, u, w = e["crop"]
        shape = np.array([u - x, w - y])
        offset = (max(shape) - shape) // 2
        hull = np.array(v["hull"]) - [x, y] + offset
        if np.any((hull < 0) | (hull >= len(im))):
            raise ValueError("outside crop")
        data.append(aligned(im, hull, size))
    return np.concatenate(data)


def unit(a):
    v = np.linalg.norm(a, axis=-1, keepdims=True)
    if (v <= 0).any() or not np.isfinite(v).all():
        raise ValueError("empty descriptor")
    return a / v


def run(folder, weights, options, out, side=224, batch=6):
    import timm
    import torch

    t0 = time.monotonic()
    key = folder / "crops/plan.json"
    cfg = load_json(key)
    opt = load_json(options)
    data = load_json(folder / "tracks.json")
    if (
        data["split"] != "train"
        or cfg["split"] != "train"
        or cfg["tracks"] != digest(folder / "tracks.json")
        or digest(weights) != opt["sha256"]
        or side % opt["patch"]
    ):
        raise ValueError("wrong split, tracks or weights")
    rows = [e for group in cfg["objects"] for e in group["images"]]
    ids = [e["index"] for e in rows]
    if len(set(ids)) != len(rows):
        raise ValueError("duplicate source")
    cv2.setNumThreads(1)
    torch.set_num_threads(opt["threads"])
    model = timm.create_model(
        opt["name"],
        pretrained=False,
        checkpoint_path=str(weights),
        dynamic_img_size=True,
    ).eval()
    mean, std = (np.array(model.pretrained_cfg[k], dtype="f") for k in ("mean", "std"))
    descriptors = []
    for i in range(0, len(rows), batch):
        pixels = batch_tensor(
            rows[i : i + batch], folder / "crops", data["views"], side
        )
        tensor = torch.from_numpy(
            (pixels[..., None] / np.float32(255.0) - mean) / std
        ).permute(0, 3, 1, 2)
        with torch.inference_mode():
            q = model.forward_features(tensor).numpy()
        head = unit(q[:, 0])
        tokens = q[:, model.num_prefix_tokens :]
        pooled = unit(tokens.mean(1))
        n = side // opt["patch"]
        center = unit(
            tokens.reshape(-1, n, n, opt["dim"])[:, n // 4 : n - n // 4].mean((1, 2))
        )
        descriptors.append(np.stack([head, pooled, center], axis=1))
        if i % (batch * 10) == 0:
            print(i, len(rows), round(time.monotonic() - t0, 1))
    a = unit(np.concatenate(descriptors).reshape(len(rows), 2, 3, opt["dim"]).mean(1))
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / "features.npz", images=a, views=np.asarray(ids))
    publish(
        out / "binding.json",
        dict(
            code=digest(Path(__file__)),
            plan=digest(key),
            options=opt,
            sha256=digest(out / "features.npz"),
            side=side,
            rows=len(rows),
            seconds=time.monotonic() - t0,
            timm=timm.__version__,
            torch=str(torch.__version__),
        ),
    )
    print(a.shape, round(time.monotonic() - t0, 1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("folder", "weights", "options", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
