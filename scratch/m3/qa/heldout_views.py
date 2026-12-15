"""Extract RootSIFT landmarks exclusively from a selected evaluation split.

No model predictions or 3D surface are needed. Shared registrations are
held fixed, so these checks do not establish absolute geodetic accuracy.
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from scratch.m3.train_workspace import digest


def check_rows(rows, poses, split, expected):
    names = set()
    indices = set()
    if split not in ("val", "test") or len(rows) != expected or expected < 1:
        raise ValueError("incomplete evaluation selection")
    for row in rows:
        i = int(row["global_index"])
        name = row["filename"]
        path = Path(row["relative_path"])
        pose = poses["frames"][name]
        if (
            i in indices
            or name in names
            or not name
            or row["region"] != "A"
            or i % 10 != dict(val=5, test=0)[split]
            or row["split"] != split
            or pose["split"] != split
            or pose["global_index"] != i
            or Path(name).name != name
            or path.is_absolute()
            or ".." in path.parts
            or len(path.parts) != 2
            or path.parts != (row["flight"], name)
        ):
            raise ValueError("unbound evaluation view")
        indices.add(i)
        names.add(name)


def check_lock(lock, expected):
    if lock is None or not expected or digest(lock) != expected:
        raise ValueError("test requires frozen choices")
    data = json.loads(lock.read_text())
    if (
        data.get("phase") != "frozen_before_test"
        or not data.get("candidates")
        or not data.get("inputs")
    ):
        raise ValueError("incomplete lock")
    for path, sha in data["inputs"].items():
        if digest(Path(path)) != sha:
            raise ValueError("locked input changed")
    return expected


def select(frozen, selection, poses, split, lock=None, expected=None):
    info = json.loads(selection.read_text())
    if digest(frozen) != info["frozen_sha256"]:
        raise ValueError("unknown frame table")
    if split == "test":
        check_lock(lock, expected)
    with frozen.open(encoding="utf-8-sig") as f:
        all_rows = list(csv.DictReader(f))
    if (
        len(all_rows) != sum(info["split"].values())
        or len(set(x["filename"] for x in all_rows)) != len(all_rows)
        or len(set(x["global_index"] for x in all_rows)) != len(all_rows)
    ):
        raise ValueError("cross-split duplicates")
    rows = [x for x in all_rows if x["split"] == split]
    check_rows(rows, poses, split, info["split"][split])
    return sorted(rows, key=lambda row: int(row["global_index"]))


def spatial_indices(xy, quality, wh, count, bins=12):
    """Spread points over a grid, and emit at most one orientation per pixel."""
    if (
        count < 1
        or len(quality) != len(xy)
        or np.any(xy < 0)
        or not np.all(xy < wh)
        or not np.isfinite(quality).all()
        or bins < 1
    ):
        raise ValueError("invalid corners")
    order = np.lexsort((np.arange(len(xy)), -quality))
    loc = xy.astype(np.int64)
    _, first = np.unique((loc[:, 1] * wh[0] + loc[:, 0])[order], return_index=True)
    ids = order[np.sort(first)]
    block = (xy[ids] * bins / wh).astype(np.int64)
    group = block[:, 1] * bins + block[:, 0]
    # Rank within a cell in response order, then interleave by rank.
    p = np.argsort(group, kind="stable")
    seq = np.arange(len(ids))
    change = np.r_[True, np.diff(group[p]) != 0]
    rank = np.empty_like(p)
    rank[p] = seq - np.maximum.accumulate(seq * change)
    return ids[np.argsort(rank, kind="stable")[:count]]


def detect(photo, cam, limit):
    _, _, center, rot, k, d, wh = cam
    raw = photo.read_bytes()
    from hashlib import sha256

    source = sha256(raw).hexdigest()
    image = cv2.imdecode(
        np.frombuffer(raw, np.uint8),
        cv2.IMREAD_REDUCED_GRAYSCALE_2 | cv2.IMREAD_IGNORE_ORIENTATION,
    )
    if image is None or not np.array_equal(image.shape[::-1], (wh + 1) // 2):
        raise ValueError("mismatched photo size")
    if (
        not np.isfinite([*center, *rot.ravel(), *k.ravel(), *d.ravel()]).all()
        or not np.allclose(rot @ rot.T, np.eye(3), atol=1e-7)
        or np.linalg.det(rot) < 0
    ):
        raise ValueError("invalid calibrated camera")
    sift = cv2.SIFT_create(nfeatures=limit * 3, contrastThreshold=0.025)
    kp = sift.detect(image)
    if len(kp) < 2:
        raise ValueError("insufficient image texture")
    xy = np.asarray([p.pt for p in kp])
    ix = spatial_indices(
        xy, np.array([p.response for p in kp]), np.asarray(image.shape[::-1]), limit
    )
    picked, desc = sift.compute(image, [kp[j] for j in ix])
    if len(picked) != len(ix) or len(desc) < 2 or np.any(desc.sum(1) <= 0):
        raise ValueError("missing descriptors")
    # COLMAP pixel coordinates use half-integer centres, OpenCV SIFT uses 0 at first centre.
    uv = (np.array([p.pt for p in picked]) + 0.5) * wh / np.array(image.shape[::-1])
    norm = cv2.undistortPoints(uv.reshape(-1, 1, 2), k, d)[:, 0]
    rays = np.column_stack([norm, np.ones(len(uv))]) @ rot
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    verified = cv2.projectPoints(rays @ rot.T, np.zeros(3), np.zeros(3), k, d)[0][:, 0]
    if np.max(np.abs(verified - uv)) > 1e-3:
        raise ValueError("camera round trip failed")
    rootsift = np.sqrt(desc / desc.sum(axis=1, keepdims=True))
    return source, dict(
        uv=uv, ray=rays, desc=rootsift, center=center, rotation=rot, K=k, D=d, wh=wh
    )


def run(frozen, selection, out, split, limit, lock, expected):
    from common import load_config
    from scratch.m3.photo_surface import cameras

    config = load_config()["project"]
    pose_file = Path(config["stage1_sem"]) / "gate3/poses_local.json"
    root = Path(config["photo_root"]).resolve()
    poses = json.loads(pose_file.read_text())["A"]
    rows = select(frozen, selection, poses, split, lock, expected)
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(
        code=digest(Path(__file__)),
        frozen=digest(frozen),
        selection=digest(selection),
        poses=digest(pose_file),
        split=split,
        expected_lock=expected,
        limit=limit,
        opencv=cv2.__version__,
        pixel_centres="COLMAP",
        indices=[int(r["global_index"]) for r in rows],
    )
    binding = out / "binding.json"
    if binding.exists() and json.loads(binding.read_text()) != meta:
        raise ValueError("changed evaluation job")
    if not binding.exists():
        binding.write_text(json.dumps(meta, indent=2) + "\n")
    receipts = []
    for cam in cameras(rows, poses, split):
        i, name, *_ = cam
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError("invalid path")
        p = out / f"{i}.npz"
        side = out / f"{i}.json"
        if side.exists():
            rec = json.loads(side.read_text())
            if (
                rec["gi"] != i
                or rec["source"] != digest(path)
                or rec["sha"] != digest(p)
                or rec["binding"] != digest(binding)
            ):
                raise ValueError("invalid checkpoint")
        else:
            source, arrays = detect(path, cam, limit)
            np.savez(p, **arrays)
            rec = dict(
                gi=i,
                source=source,
                sha=digest(p),
                points=len(arrays["uv"]),
                binding=digest(binding),
            )
            side.write_text(json.dumps(rec) + "\n")
        receipts.append(rec)
        if len(receipts) % 5 == 0 or len(receipts) == 1:
            print(split, len(receipts), "/", len(rows), rec["points"], flush=True)
    if split == "test":
        check_lock(lock, expected)
    if digest(pose_file) != meta["poses"] or digest(frozen) != meta["frozen"]:
        raise ValueError("changed selection")
    (out / "views.json").write_text(
        json.dumps(dict(meta=meta, views=receipts), indent=2) + "\n"
    )
    print("ready", split, len(rows), sum(r["points"] for r in receipts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("frozen", "selection", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--limit", type=int, default=16000)
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--expected")
    cv2.setNumThreads(3)
    cv2.setRNGSeed(5)
    run(**vars(parser.parse_args()))
