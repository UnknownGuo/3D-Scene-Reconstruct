"""Find geometrically verified matches among held-out cameras only."""

import argparse
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np
from scratch.m3.train_workspace import digest


def metadata(folder):
    binding = folder / "binding.json"
    info = json.loads((folder / "views.json").read_text())
    meta = info["meta"]
    rows = info["views"]
    if meta != json.loads(binding.read_text()) or meta["split"] not in ("val", "test"):
        raise ValueError("invalid view binding")
    ids = [r["gi"] for r in rows]
    residue = {"val": 5, "test": 0}[meta["split"]]
    if (
        not ids
        or ids != sorted(set(ids))
        or ids != meta["indices"]
        or any(i % 10 != residue for i in ids)
    ):
        raise ValueError("wrong split or incomplete views")
    views = {}
    for row in rows:
        i = row["gi"]
        p = folder / f"{i}.npz"
        if row["binding"] != digest(binding) or digest(p) != row["sha"]:
            raise ValueError("view changed")
        with np.load(p) as data:
            view = {
                k: data[k] for k in ("wh", "K", "D", "rotation", "center", "ray", "uv")
            }
        if (
            view["ray"].shape != (row["points"], 3)
            or view["uv"].shape != (row["points"], 2)
            or not np.allclose(np.linalg.norm(view["ray"], axis=1), 1.0)
        ):
            raise ValueError("invalid observations")
        views[i] = view
    return meta, views


def project(x, v):
    xc = (x - v["center"]) @ v["rotation"].T
    uv = cv2.projectPoints(xc, np.zeros(3), np.zeros(3), v["K"], v["D"])[0][:, 0]
    return uv, xc[:, 2]


def probes(v, levels):
    x, y = np.meshgrid(*[np.linspace(0.05, 0.95, n) for n in (12, 9)])
    uv = np.column_stack([x.ravel(), y.ravel()]) * v["wh"]
    xy = cv2.undistortPoints(uv[:, None], v["K"], v["D"])[:, 0]
    rays = np.column_stack([xy, np.ones(len(xy))]) @ v["rotation"]
    rays = rays[rays[:, 2] < -0.1]
    c = v["center"]
    return np.vstack([c + rays * ((z - c[2]) / rays[:, 2:]) for z in levels])


def pair_score(sample, c, v):
    if not len(sample):
        return 0.0
    a = sample - c
    b = sample - v["center"]
    focal = np.diag(v["K"])[:2]
    xc = b @ v["rotation"].T
    # Coarse view overlap independent of the actual reconstructed surface.
    visible = (xc[:, 2] > 0) & (
        np.abs(xc[:, :2]) * focal <= xc[:, 2:] * v["wh"] * 0.52
    ).all(axis=1)
    dot = (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    angle = np.degrees(np.arccos(dot.clip(-1, 1)))
    accepted = visible & (angle > 4.0) & (angle < 70.0)
    return float(np.mean(accepted * np.exp(-0.5 * ((angle - 18.0) / 27.0) ** 2)))


def pairs(views, levels, neighbors):
    chosen = set()
    if neighbors < 2 or not np.isfinite(levels).all() or not len(levels):
        raise ValueError("invalid matching parameters")
    for i, cam in views.items():
        samples = probes(cam, levels)
        order = sorted(
            [
                (-pair_score(samples, cam["center"], v), j)
                for j, v in views.items()
                if j != i
            ]
        )
        for negative, j in order[:neighbors]:
            if negative < 0:
                chosen.add(tuple(sorted((i, j))))
    return sorted(chosen)


def verified(va, vb, ids, minimum, maximum):
    """Pair triangulation uses only rays and camera centres. Nothing is snapped to a surface."""
    if not len(ids):
        return np.empty((0, 2), np.int32)
    a = va["ray"][ids[:, 0]]
    b = vb["ray"][ids[:, 1]]
    cross = (a * b).sum(1)
    good = (cross < np.cos(np.radians(minimum))) & (cross > 0.0)
    if not good.any():
        return np.empty((0, 2), np.int32)
    a, b, cross, ids = a[good], b[good], cross[good], ids[good]
    r = vb["center"] - va["center"]
    ta = (a @ r - cross * (b @ r)) / (1 - cross**2)
    tb = (cross * (a @ r) - (b @ r)) / (1 - cross**2)
    mid = 0.5 * (va["center"] + ta[:, None] * a + vb["center"] + tb[:, None] * b)
    valid = (ta > 0) & (tb > 0)
    for n, cam in enumerate((va, vb)):
        uv, d = project(mid, cam)
        valid &= (d > 0) & (
            np.linalg.norm(uv - cam["uv"][ids[:, n]], axis=1) <= maximum
        )
    return ids[valid].astype(np.int32)


def match(left, right, ratio):
    (a, ia), (b, ib) = left, right
    index, dist = ib.knnSearch(a, 2, params={"checks": 64})
    good = np.flatnonzero(dist[:, 0] < ratio**2 * dist[:, 1])
    if not len(good):
        return np.empty((0, 2), np.int32)
    j = index[good, 0]
    back, dist = ia.knnSearch(b[j], 2, params={"checks": 64})
    ok = (back[:, 0] == good) & (dist[:, 0] < ratio**2 * dist[:, 1])
    return np.column_stack([good[ok], j[ok]]).astype(np.int32)


def index(desc, seed):
    cv2.setRNGSeed(int(seed))
    return desc, cv2.flann_Index(desc, dict(algorithm=1, trees=5))


def run(folder, out, neighbors, levels, ratio, minimum, maximum):
    if not 0 < ratio < 1 or not 0 < minimum < 90 or maximum <= 0:
        raise ValueError("invalid thresholds")
    meta, views = metadata(folder)
    queue = pairs(views, levels, neighbors)
    if not queue:
        raise ValueError("no overlapping views")
    cfg = dict(
        code=digest(Path(__file__)),
        views=digest(folder / "views.json"),
        split=meta["split"],
        neighbors=neighbors,
        levels=levels,
        ratio=ratio,
        min_angle_deg=minimum,
        max_pair_px=maximum,
        opencv=cv2.__version__,
        pairs=[list(k) for k in queue],
    )
    out.mkdir(parents=True, exist_ok=True)
    binding = out / "binding.json"
    if binding.exists() and cfg != json.loads(binding.read_text()):
        raise ValueError("matching plan changed")
    if not binding.exists():
        binding.write_text(json.dumps(cfg, indent=2) + "\n")

    @lru_cache(maxsize=32)
    def get(i):
        with np.load(folder / f"{i}.npz") as a:
            return index(a["desc"], i)

    step = 30
    logs = []
    total = 0
    print("matching", len(views), "views", len(queue), "overlapping pairs", flush=True)
    for start in range(0, len(queue), step):
        p = out / f"verified_{start:05d}.npz"
        receipt = p.with_suffix(".json")
        if receipt.exists():
            r = json.loads(receipt.read_text())
            if (
                r["binding"] != digest(binding)
                or r["sha256"] != digest(p)
                or r["start"] != start
            ):
                raise ValueError("changed pair block")
        else:
            tracks = []
            raw = 0
            for i, j in queue[start : start + step]:
                cand = match(get(i), get(j), ratio)
                raw += len(cand)
                ids = verified(views[i], views[j], cand, minimum, maximum)
                tracks.append(
                    np.column_stack(
                        [np.full((len(ids), 2), [i, j], dtype=np.int32), ids]
                    )
                )
            matrix = np.vstack(tracks)
            np.savez_compressed(p, edges=matrix)
            r = dict(
                binding=digest(binding),
                start=start,
                matches=raw,
                verified=len(matrix),
                file=p.name,
                sha256=digest(p),
            )
            receipt.write_text(json.dumps(r) + "\n")
        logs.append(r)
        total += r["verified"]
        print(
            min(start + step, len(queue)),
            len(queue),
            r["matches"],
            r["verified"],
            total,
            flush=True,
        )
    if not total or cfg["views"] != digest(folder / "views.json"):
        raise ValueError("no verified matches or views changed")
    (out / "pairs.json").write_text(
        json.dumps(dict(meta=cfg, blocks=logs), indent=2) + "\n"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--neighbors", type=int, default=12)
    ap.add_argument("--levels", nargs="+", type=float, required=True)
    ap.add_argument("--ratio", type=float, default=0.79)
    ap.add_argument("--minimum", type=float, default=5.0)
    ap.add_argument("--maximum", type=float, default=4.0)
    cv2.setNumThreads(1)
    run(**vars(ap.parse_args()))
