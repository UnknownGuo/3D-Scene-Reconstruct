"""Safe cross-builder, sensor-independent triangle product. Positions in scene XYZ m; no pickle."""

import json
import os
import re
from pathlib import Path

import numpy as np

from .rtmodel import numeric_array, require_unmasked

EV = ("observed", "inferred", "placeholder", "unknown")
MAT = [
    "concrete",
    "brick",
    "roof_metal",
    "tile",
    "asphalt",
    "plastic",
    "water",
    "metal",
    "rubber",
    "soil_dry",
    "soil_wet",
    "grass",
    "crop",
    "canopy",
    "wood",
    "shrub",
    "stone",
]
KINDS = ["terrain", "building", "canopy", "trunk", "shrub", "bridge", "pier", "vehicle", "other"]


def default(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(type(x))


def _s(x):
    return json.dumps(
        x, allow_nan=False, ensure_ascii=False, default=default, separators=(",", ":")
    )


def face_codes(values, allowed, count):
    """Check shape and original integer range before decoding or narrowing."""
    a = numeric_array(values)
    if (a.dtype.kind not in "iu" or a.shape != (count,)
            or (a.size and (a.min() < 0 or a.max() >= len(allowed)))):
        raise ValueError("face code outside shared dictionary")
    return a


def normalize(x, allowed, n):
    if isinstance(x, str):
        return np.full(n, allowed.index(x), np.uint8)
    # Inspect the original elements of mixed sequences. Element 0 in EV
    # means observed, so accepting False as an integer would fabricate evidence.
    require_unmasked(x)
    a = np.asarray(x) if isinstance(x, np.ndarray) else np.asarray(x, dtype=object)
    if a.dtype.kind in "SU" or (a.dtype.kind == "O" and
                                all(isinstance(v, (str, bytes)) for v in a.flat)):
        if a.shape != (n,):
            raise ValueError((a.shape, n))
        names, inds = np.unique(a.astype(str), return_inverse=True)
        return np.array([allowed.index(m) for m in names], np.uint8)[inds.reshape(-1)]
    return face_codes(x, allowed, n).astype(np.uint8, copy=False)


def face_groups(groups, count, *, scalar=False):
    """One signed 32-bit label per triangle, or an integer scalar at the builder API."""
    raw = numeric_array(groups)
    bounds = np.iinfo(np.int32)
    if raw.dtype.kind not in "iu" or (
        raw.shape != (count,) and not (scalar and raw.ndim == 0)
    ) or (raw.size and (int(raw.min()) < bounds.min or int(raw.max()) > bounds.max)):
        raise ValueError("invalid face groups")
    return np.broadcast_to(raw.astype("<i4", copy=False), (count,))


def geometry(oid, v, f, transform):
    v = numeric_array(v).astype("<f8", copy=False)
    f = numeric_array(f)
    if (
        v.ndim != 2
        or f.ndim != 2
        or v.shape[1] != 3
        or f.shape[1] != 3
        or not len(f)
        or not np.isfinite(v).all()
    ):
        raise ValueError("invalid vertex/face array for " + oid)
    if f.dtype.kind not in "iu" or f.min() < 0 or f.max() >= len(v) or f.max() > np.iinfo(np.int32).max:
        raise ValueError("invalid indices for " + oid)
    t = np.eye(4) if transform is None else numeric_array(transform).astype("<f8", copy=False)
    if (
        t.shape != (4, 4)
        or not np.isfinite(t).all()
        or not np.allclose(t[3], [0, 0, 0, 1])
        or abs(np.linalg.det(t[:3, :3])) < 1.0e-10
    ):
        raise ValueError("bad transform")
    return v, f, t


def put(
    root, site, oid, kind, v, f, mat, evidence, groups=0, meta=None, transform=None, prototype=None
):
    """Write one builder's triangle set atomically, using the shared material dictionary."""
    if (
        not re.fullmatch("[a-zA-Z][a-zA-Z0-9_]{0,47}", oid)
        or not re.fullmatch("[a-zA-Z0-9_]+", site)
        or kind not in KINDS
    ):
        raise ValueError((site, oid, kind))
    v, f, t = geometry(oid, v, f, transform)
    n = len(f)
    m = normalize(mat, MAT, n)
    e = normalize(evidence, EV, n)
    g = face_groups(groups, n, scalar=True)
    head = {
        "oid": oid,
        "site": site,
        "kind": kind,
        "meta": meta or {},
        "prototype": prototype,
        "materials": MAT,
        "evidence": EV,
    }
    d = Path(root) / site
    d.mkdir(parents=True, exist_ok=True)
    p = d / (oid + ".npz")
    tmp = d / ("." + oid + str(os.getpid()) + ".tmp")
    with tmp.open("wb") as w:
        np.savez(
            w,
            header=_s(head),
            v=v,
            f=np.asarray(f, dtype="<i4"),
            mat=m,
            evidence=e,
            groups=g,
            transform=t,
        )
    tmp.replace(p)
    return p


def read(path, coded=False):
    """Read one triangle set. Coded mode requires the exact shared dictionaries."""
    with np.load(path, allow_pickle=False) as z:
        data = json.loads(str(z["header"]))
        v, f, t = geometry(data["oid"], z["v"], z["f"], z["transform"])
        data.update(v=v, f=f, transform=t, groups=face_groups(z["groups"], len(f)))
        names, ev = data.pop("materials"), data.pop("evidence")
        if coded and (tuple(names) != tuple(MAT) or tuple(ev) != EV):
            raise ValueError("different coding dictionary")
        for key, labels in (("mat", names), ("evidence", ev)):
            indices = face_codes(z[key], labels, len(f))
            data[key] = indices if coded else np.asarray(labels)[indices]
        return data
