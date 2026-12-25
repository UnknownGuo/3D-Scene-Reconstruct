"""Site-neutral, process-local access to a digest-checked manifest. No photo reader."""

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import shapely as sh

cv2.setNumThreads(1)
home = Path.cwd().resolve()
P = Path(os.environ["UPSTREAM"]).resolve()


def load(p):
    return json.loads(Path(p).read_text())


def check(b, msg):
    if not b:
        raise ValueError(msg)


job = load(home / "job.json")
site = job["id"]


def dest(s):
    check(s == site, "site mismatch")
    return home


def file(k):
    f = (P / k).resolve()
    check(f.is_relative_to(P) and f.is_file() and k in job["files"], "unlisted input " + str(k))
    return f


def basefile(n):
    return file(job["base"][n])


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def clean(a):
    if isinstance(a, dict):
        return {str(k): clean(v) for k, v in a.items()}
    if isinstance(a, (tuple, list)):
        return [clean(v) for v in a]
    if isinstance(a, (np.generic, np.ndarray)):
        return clean(a.tolist())
    if isinstance(a, float) and not np.isfinite(a):
        return None
    return a


def dump(path, d):
    path = Path(path).resolve()
    check(path.is_relative_to(home), "outside run")
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(clean(d), ensure_ascii=False, allow_nan=False, indent=1))
    tmp.replace(path)


def xy(c, W):
    return np.stack([c % W, c // W], -1) * 0.5 + 0.25


def cells(p, W):
    x, y = np.moveaxis(np.floor(np.array(p)[..., :2] * 2).astype(int), -1, 0)
    return x + y * W


def boxes(c, W):
    x, y = xy(c, W).T
    return sh.box(x - 0.25, y - 0.25, x + 0.25, y + 0.25)


def boxcells(p, shape, n=0):
    H, W = shape
    x, y, X, Y = p.bounds
    j, i = np.mgrid[
        max(0, int(np.floor(2 * y)) - n) : min(H, int(np.ceil(2 * Y)) + n),
        max(0, int(np.floor(2 * x)) - n) : min(W, int(np.ceil(2 * X)) + n),
    ]
    return (j * W + i).ravel()


def hitcells(p, shape):
    cc = boxcells(p, shape)
    return cc[sh.intersects(p, boxes(cc, shape[1]))]


@lru_cache(None)
def data(s):
    dest(s)
    frames = load(file(job["geometry"]))["frames"]
    fs = {
        f["name"]: (
            np.array(f["R"]),
            np.array(f["t"]),
            np.array(f["center"]),
            np.array(f["K"]),
            *f["shape"][::-1],
        )
        for f in frames
    }
    assert list(fs) == [t["name"] for t in job["frames"]] == load(basefile("domain.json"))["views"]
    assert all(a["role"] == "modeling" for a in job["frames"])
    a = dict(np.load(basefile("land.npz")))
    inv = {q["id"]: q for q in load(basefile("inventory.json"))}
    return None, None, None, fs, a, inv, np.array(job["offset"])


def name(s, j):
    return job["frames"][j]["name"]


def dets(s, n, mode="new"):
    row = job["frames"][list(data(s)[3]).index(n)]
    assert row["role"] == "modeling"
    with np.load(file(row["mask"])) as a:
        check(str(a["name"]) == n, "image binding")
        return json.loads(str(a["dets"]))


@lru_cache(None)
def inputs(s):
    dest(s)
    return dict(np.load(basefile("grid.npz"))), dict(np.load(basefile("plane.npz"))), data(s)[4]


@lru_cache(None)
def fused_cloud(s):
    o = data(s)[6]
    g, p, a = inputs(s)
    with np.load(file(job["cloud"])) as arr:
        X = arr["xyz"].astype(float) - o
        idx = arr["indices"]
        c = cells(X, a["src"].shape[1])
    assert np.array_equal(np.bincount(c, minlength=a["src"].size), g["num"].ravel())
    return X, c, idx


@lru_cache(None)
def oldmesh(s):
    return dict(np.load(dest(s) / "original.npz"))


@lru_cache(None)
def obj(s, k):
    a = oldmesh(s)
    return a[k + "_v"].astype(float), a[k + "_f"], a[k + "_M"].astype(float)


def world(V, M):
    return V @ M[:3, :3].T + M[:3, 3]


def mesh(s, k):
    v, f, m = obj(s, k)
    return world(v, m), f


@lru_cache(None)
def cars(s, allcars=False):
    return [
        k
        for k, q in data(s)[5].items()
        if q["cls"] == "vehicle" and (allcars or q["status"] != "candidate")
    ]


def housing(s):
    return [
        k for k, q in data(s)[5].items() if q["cls"] == "building" and q["status"] != "candidate"
    ]


@lru_cache(None)
def shell(s, k):
    return sh.MultiPoint(mesh(s, k)[0][:, :2]).convex_hull


@lru_cache(None)
def asset(t):
    return dict(np.load(file(job["assets"][t])))


def nominal(s, k):
    return world(asset(data(s)[5][k]["template"])["contacts"], obj(s, k)[2])


@lru_cache(None)
def terrain(s):
    return oldmesh(s)["land"]


def asf(x):
    return np.asarray(x, dtype="f").astype(float)


def quant(x):
    a = np.asarray(x, float)
    a = a[np.isfinite(a)]
    return dict(n=len(a), p50_p90_max=np.percentile(a, [50, 90, 100]).tolist() if len(a) else None)


def project(x, f):
    R, t, C, K, w, h = f
    a = x @ R.T + t
    z = a[:, 2]
    u = a[:, :2] * K.diagonal()[:2] / np.maximum(z[:, None], 1.0e-6) + K[:2, 2]
    ok = (z > 0) & (u[:, 0] >= 0) & (u[:, 0] < w) & (u[:, 1] >= 0) & (u[:, 1] < h)
    return u, z, ok


def depth(p):
    with open(p, "rb") as f:
        h = f.read(128).split(b"&", 3)
        check(len(h) == 4, "short header")
        w, j, c = map(int, h[:3])
        check(w > 0 and j > 0 and c == 1, "depth shape")
        start = f.tell() - len(h[3])
        check(f.seek(0, 2) == start + 4 * w * j, "depth payload length")
        f.seek(start)
        return np.fromfile(f, "<f4").reshape(j, w)


def unpack(m):
    return np.unpackbits(
        np.frombuffer(bytes.fromhex(m["data"]), np.uint8), count=m["h"] * m["w"]
    ).reshape(m["h"], m["w"])


def masks(shape, dets, cap=True):
    a = np.zeros(shape, np.uint8)
    for q in dets:
        if "mask" not in q or (cap and not q.get("cap5", True)):
            continue
        m = q["mask"]
        x, y, w, h = [m[k] for k in "xywh"]
        check(0 <= x and 0 <= y and x + w <= shape[1] and y + h <= shape[0], "invalid mask bounds")
        a[y : y + h, x : x + w] |= unpack(m) << (q["cid"] - 1)
    return a
