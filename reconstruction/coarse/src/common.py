"""Reusable, scene-relative local metric grid and object interchange. Coordinates are always Z-up metres."""

import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

cv2.setNumThreads(2)


def ensure(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    with open(p, "rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def cast(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(str(type(x)))


def save(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    a = p.with_suffix(p.suffix + ".part")
    a.write_text(
        json.dumps(obj, ensure_ascii=False, separators=(",", ":"), default=cast, allow_nan=False)
    )
    a.replace(p)


def png(p, img):
    from PIL import Image

    Image.fromarray(np.asarray(img, "uint8")).save(p)


def qtiles(v):
    return np.round(np.nanpercentile(v, [0, 5, 25, 50, 75, 95, 100]), 2).tolist() if len(v) else []


def components(geom):
    if geom is None or geom.is_empty:
        return []
    return (
        [geom]
        if geom.geom_type == "Polygon"
        else [s for t in getattr(geom, "geoms", []) for s in components(t)]
    )


def disk(r):
    r = max(0, round(r))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def dil(a, r):
    return cv2.dilate(a.astype("u1"), disk(r)).astype(bool)


def close(a, r):
    return cv2.morphologyEx(a.astype("u1"), cv2.MORPH_CLOSE, disk(r)).astype(bool)


def opening(a, r):
    return cv2.morphologyEx(a.astype("u1"), cv2.MORPH_OPEN, disk(r)).astype(bool)


def erode(a, r):
    return cv2.erode(a.astype("u1"), disk(r)).astype(bool)


def nearest(a, valid):
    ensure(valid.any(), "no local support for height interpolation")
    d, ii = ndi.distance_transform_edt(~valid, return_indices=True)
    return a[tuple(ii)], d


def cfgpath():
    return Path(os.environ.get("SCENE_CONFIG", "configs/area_A.json")).expanduser().resolve()


class Scene:
    def __init__(self, path=None):
        self.file = Path(path or cfgpath()).resolve()
        self.config = read(self.file)
        self.id = self.config["id"]
        ensure(self.id and all(t.isalnum() or t in "_-" for t in self.id), "bad scene key")
        self.source = self.path("root")
        self.lib = self.path("library")
        self.work = Path(os.environ.get("SCENE_WORK", "work")) / self.id
        self.out = Path(os.environ.get("SCENE_OUT", "products")) / self.id
        for p in [self.work, self.out]:
            p.mkdir(exist_ok=True, parents=True)
        self.names = self.config["class_names"]
        ensure(
            self.names
            == [
                "unknown",
                "building",
                "hard_ground",
                "woody_vegetation",
                "grass",
                "bare_soil",
                "water",
                "vehicle",
            ],
            "expected canonical seven-class schema with unknown at index zero",
        )
        ensure(float(self.config["tile_m"]) > 0, "positive tile size required")
        widths = self.config.get("height_bands_m", [3.15, 13.4, 32])
        ensure(
            len(widths) > 0 and widths[0] > 0 and (np.diff(widths) > 0).all(), "unordered height bands"
        )

    def path(self, k):
        p = Path(os.path.expandvars(self.config[k])).expanduser()
        return p if p.is_absolute() else self.file.parent / p

    def evidence(self):
        a = read(self.work / "evidence.json")
        ensure(
            self.id == a["id"] and a["config"] == sha(self.file),
            "input configuration changed; regenerate this run",
        )
        return a


class Grid:
    def __init__(self, meta):
        self.meta = meta
        self.origin = np.array([meta["x0"], meta["y0"]], float)
        self.s = float(meta["step"])
        self.w = int(meta["nx"])
        self.h = int(meta["ny"])
        self.shape = (self.h, self.w)
        ensure(
            self.h > 0 and self.w > 0 and self.s > 0 and np.isfinite(self.origin).all(),
            "invalid local grid",
        )

    def xy(self, row, col):
        return np.stack([col, row], -1) * self.s + self.origin + self.s * 0.5

    def rc(self, xy):
        return np.floor((np.asarray(xy) - self.origin) / self.s).astype("i")[..., ::-1]

    def valid(self, rc):
        return (rc[..., 0] >= 0) & (rc[..., 0] < self.h) & (rc[..., 1] >= 0) & (rc[..., 1] < self.w)

    def value(self, a, xy, fill=np.nan):
        rc = self.rc(xy)
        return np.where(
            self.valid(rc), a[rc[..., 0].clip(0, self.h - 1), rc[..., 1].clip(0, self.w - 1)], fill
        )

    def bilinear(self, a, xy):
        x = np.asarray(xy).reshape(-1, 2)
        rc = ((x - self.origin) / self.s - 0.5)[:, ::-1]
        return ndi.map_coordinates(a, rc.T, order=1, mode="nearest")

    def centers(self, mask):
        return self.xy(*np.where(mask))

    def draw(self, polys):
        out = np.zeros(self.shape, np.uint8)
        for g in polys:
            for p in components(g):
                rings = [
                    np.int32(np.rint(((np.array(r.coords) - self.origin) / self.s - 0.5) * 16))
                    for r in [p.exterior] + list(p.interiors)
                ]
                cv2.fillPoly(out, rings, 1, shift=4)
        return out > 0


def base(s):
    q = np.load(s.work / "base.npz")
    d = {k: q[k] for k in q.files}
    g = Grid(s.evidence()["grid"])
    return g, d


def tile_name(xy, size):
    return "_".join(["%+03d" % i for i in np.floor(np.array(xy) / size).astype(int)])


def verify_faces(v, f):
    ensure(
        v.ndim == 2 and f.ndim == 2 and v.shape[1] == 3 and f.shape[1] == 3 and len(f) > 0,
        "expected non-empty triangles",
    )
    ensure(np.isfinite(v).all() and f.min() >= 0 and f.max() < len(v), "invalid vertices/indices")


def groupfile(s, key, objs):
    # all meshes metric, vertex ranges local to each object, with independent variable length arrays
    vv = []
    ff = []
    index = []
    nv = nf = 0
    parts = []
    for meta, v, f, flags in objs:
        v = np.asarray(v, "f4")
        f = np.asarray(f, "i4")
        verify_faces(v, f)
        parts.append(np.zeros(len(v), "u1") if flags is None else np.asarray(flags, "u1"))
        ensure(len(parts[-1]) == len(v), "attribute length")
        vv.append(v)
        ff.append(f)
        index.append(dict(**meta, v0=nv, nv=len(v), f0=nf, nf=len(f)))
        nv += len(v)
        nf += len(f)
    q0 = s.work / (key + ".npz")
    np.savez(
        q0,
        v=np.vstack(vv) if vv else np.empty((0, 3), "f4"),
        f=np.vstack(ff) if ff else np.empty((0, 3), "i4"),
        part=np.concatenate(parts) if parts else np.empty(0, "u1"),
    )
    save(s.work / (key + ".json"), index)
    print(key, len(index), "items", nv, "vertices", nf, "triangles")


def decode(s, key):
    d = read(s.work / (key + ".json"))
    q = np.load(s.work / (key + ".npz"))
    v, f, p = q["v"], q["f"], q["part"]
    for a in d:
        b, t = a["v0"], a["f0"]
        yield a, v[b : b + a["nv"]], f[t : t + a["nf"]], p[b : b + a["nv"]]
