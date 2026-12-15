"""Frozen DINOv3 patch descriptors from bound training images only, with resumable per-image receipts."""

import argparse
import csv
import fcntl
from pathlib import Path
import os
import time

import numpy as np
from scratch.m3.photo_surface import cameras
from scratch.m3.refine.appearance import bound_image
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest


def shape(wh, opt):
    patch = opt["patch"]
    n = opt["short_side"] // patch
    wh = np.asarray(wh)
    if wh.shape != (2,) or min(wh) <= 0 or n < 1 or opt["short_side"] != patch * n:
        raise ValueError("invalid image or patch size")
    x, y = np.rint(wh * (n / float(wh.min()))).astype(int)
    return int(y), int(x), opt["dim"]


def normalized(features, expected):
    a = np.asarray(features, np.float32)
    if a.shape != (expected[0] * expected[1], expected[2]):
        raise ValueError("unexpected patch count")
    mag = np.linalg.norm(a, axis=1, keepdims=True)
    if not np.isfinite(mag).all() or (mag <= 0).any():
        raise ValueError("invalid patch features")
    return (a / mag).reshape(expected).astype(np.float16)


def read(out, plan_sha, cam, receipt, opt):
    gi, rel, *_, wh = cam
    h = load_json(out / f"{gi}.json")
    f = out / f"{gi}.npy"
    if gi % 5 == 0 or h != dict(
        binding=plan_sha,
        gi=gi,
        name=rel,
        wh=wh.tolist(),
        receipt=receipt,
        sha256=digest(f),
    ):
        raise ValueError("changed tokens or source")
    arr = np.load(f, mmap_mode="r", allow_pickle=False)
    if arr.dtype != np.float16 or arr.shape != shape(wh, opt):
        raise ValueError("wrong descriptor shape")
    return arr


def priority_order(records, priority):
    queues = {}
    for cam in records:
        gi = cam[0]
        if gi % 5 == 0 or gi in queues:
            raise ValueError("holdout or duplicate")
        queues[gi] = cam
    keys = list(dict.fromkeys([*priority, *queues]))
    if not set(keys).issubset(queues):
        raise ValueError("unregistered priority image")
    return [queues[k] for k in keys]


def run(selection, seg, weights, options, out, priority):
    import cv2
    import torch
    import timm
    from common import load_config

    cfg = load_config()["project"]
    poses = Path(cfg["stage1_sem"]) / "gate3/poses_local.json"
    table = selection.with_name("A.csv")
    index = load_json(seg / "index.json")
    opt = load_json(options)
    expected = load_json(selection)["tables"]["A"]
    if (
        expected["sha256"] != digest(table)
        or expected["sha256"] != index["table_sha256"]
        or expected["rows"] != index["frames"]
        or digest(weights) != opt["sha256"]
        or weights.suffix != ".safetensors"
    ):
        raise ValueError("invalid data or checkpoint")
    with table.open() as f:
        frames = list(cameras(csv.DictReader(f), load_json(poses)["A"]))
    needed = []
    for q in priority:
        with q.open() as f:
            needed.extend(int(row["global_index"]) for row in csv.DictReader(f))
    order = priority_order(frames, needed)
    if len(order) != expected["rows"]:
        raise ValueError("missing images")
    out.mkdir(exist_ok=True, parents=True)
    fd = (out / "lock").open("a")
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    cv2.setNumThreads(1)
    torch.set_num_threads(opt["threads"])
    model = timm.create_model(
        opt["name"],
        pretrained=False,
        checkpoint_path=str(weights),
        dynamic_img_size=True,
    ).eval()
    mean, std = [list(model.pretrained_cfg[k]) for k in ["mean", "std"]]
    binding = dict(
        code=digest(Path(__file__)),
        index=digest(seg / "index.json"),
        table=digest(table),
        poses=digest(poses),
        split="train",
        frames=len(order),
        options=opt,
        torch=str(torch.__version__),
        timm=timm.__version__,
        opencv=cv2.__version__,
        prefix=model.num_prefix_tokens,
        mean=mean,
        std=std,
    )
    info = out / "binding.json"
    if info.exists() and load_json(info) != binding:
        raise ValueError("incompatible cache")
    if not info.exists():
        publish(info, binding)
    key = digest(info)
    records = {}
    since = time.monotonic()
    for i, cam in enumerate(order):
        gi, name, *_, wh = cam
        receipt = index["receipts"][f"seg_{gi}"]
        dst = out / f"{gi}.npy"
        done = out / f"{gi}.json"
        if not done.exists():
            im = bound_image(
                Path(cfg["photo_root"]), seg, index["receipts"], cam, opt["reduction"]
            )
            sizes = shape(wh, opt)
            y, x, _ = sizes
            rgb = cv2.resize(
                im, (x * opt["patch"], y * opt["patch"]), interpolation=cv2.INTER_AREA
            )[:, :, ::-1]
            batch = np.ascontiguousarray(
                (rgb.astype("f") / 255 - np.array(mean, "f")) / np.array(std, "f")
            )
            with torch.inference_mode():
                tokens = model.forward_features(
                    torch.from_numpy(batch).permute(2, 0, 1)[None]
                )
                features = normalized(
                    tokens[0, model.num_prefix_tokens :].numpy(), sizes
                )
            tmp = out / f"{gi}.{os.getpid()}.tmp"
            with tmp.open("wb") as stream:
                np.save(stream, features, allow_pickle=False)
            tmp.replace(dst)
            publish(
                done,
                dict(
                    binding=key,
                    gi=gi,
                    name=name,
                    wh=wh.tolist(),
                    receipt=receipt,
                    sha256=digest(dst),
                ),
            )
        read(out, key, cam, receipt, opt)
        records[str(gi)] = digest(done)
        if (i + 1) % 25 == 0 or i < 2:
            print(i + 1, len(order), round(time.monotonic() - since, 2), flush=True)
    if (
        digest(info) != key
        or digest(seg / "index.json") != binding["index"]
        or digest(weights) != opt["sha256"]
    ):
        raise ValueError("input changed while extracting")
    publish(out / "complete.json", dict(binding=key, records=records))
    print("tokens", len(records), "seconds", round(time.monotonic() - since, 1))
    fd.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["selection", "seg", "weights", "options", "out"]:
        p.add_argument(k, type=Path)
    p.add_argument("--priority", nargs="*", type=Path, default=[])
    run(**vars(p.parse_args()))
