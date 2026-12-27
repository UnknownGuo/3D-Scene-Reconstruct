"""Frozen six-building cohort and primary-image intake."""
from pathlib import Path
import ctypes
import hashlib
import json
import os
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[3]
P12 = PROJECT / "pipeline/pilots/product12-20261226-Oc24T5Uq"
V4 = ROOT.parent / "refinement4-UiR6PHhA"
SOURCE = P12 / "buildings/final4h/lod22"
CASE_KEYS = (
    "village_farm/B082", "village_farm/B055", "plymouth/B004",
    "b_block/B001", "industrial/B045", "a_full/B001",
)
sys.path.insert(0, str(P12 / "src"))
import exchange

RASTER = ctypes.CDLL(str(PROJECT / "pipeline/pilots/lod22-buildings-20261226-oK5insXI/final/depth.so")).raster
RASTER.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 4
RASTER.restype = None

def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()

def read(path):
    return Path(path).read_text(encoding="utf-8") if Path(path).suffix != ".json" else json.loads(Path(path).read_text(encoding="utf-8"))

def save(path, data):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False, default=exchange.default) + "\n", encoding="utf-8")
    temp.replace(path)

def projection(camera, points):
    camera_xyz = (points - camera["C"]) @ camera["R"].T
    projected = camera_xyz @ camera["K"].T
    return projected[:, :2] / projected[:, 2, None], camera_xyz[:, 2]

def render(camera, vertices, faces):
    h, w = camera["rgb"].shape[:2]
    uv, z = projection(camera, vertices)
    vertices = np.ascontiguousarray(np.c_[uv, z], "d")
    faces = np.ascontiguousarray(faces, "i")
    depth = np.full((h, w), np.inf, "f")
    ids = np.full((h, w), -1, "i")
    RASTER(w, h, len(faces), *[ctypes.c_void_p(a.ctypes.data) for a in (vertices, faces, depth, ids)])
    return depth, ids

def host(key):
    m = exchange.read(SOURCE / (key + ".npz"), coded=True)
    matrix = m["transform"]
    m["xyz"] = m["v"] @ matrix[:3, :3].T + matrix[:3, 3]
    return m

def camera_folder(key):
    return ROOT / "inputs" / key

def cameras(key):
    folder = camera_folder(key)
    for row in read(folder / "frames.json")["frames"]:
        with np.load(folder / row["file"], allow_pickle=False) as data:
            yield row, dict(data)

def stage_legacy(key, folder, new_host):
    site, bid = key.split("/")
    old = V4 / "cases" / key
    meta = read(old / "source.json")
    lock = read(old / "input_lock.json")
    book = read(old / "primary.json")
    if not (meta["role"] == "modeling" and meta["binding"]["modeling_only"]
            and sha(old / "source.json") == lock["files"]["source.json"]
            and book["source"] == sha(old / "input_lock.json")):
        raise ValueError("invalid V4 primary lineage")
    eligible = {r["name"]: r for r in read(P12 / "buildings/obs" / site / "cameras.json") if r["role"] == "modeling"}
    listed = {r["name"]: r for r in meta["framebook"] if r["role"] == "primary"}
    output = []
    for row in book["rows"]:
        name = row["name"]
        if (name not in eligible or name not in listed or row["source"] != meta["receipts"][name]
                or row["crop"] != listed[name]["crop"]):
            raise ValueError("unregistered or non-primary crop")
        source = old / "primary" / row["file"]
        if sha(source) != row["sha"]:
            raise ValueError("invalid crop hash")
        ex = eligible[name]
        with np.load(source, allow_pickle=False) as a:
            C, R, K = a["C"], a["R"], a["K"]
            target_K = np.asarray(ex["K"], float)
            target_K[:2, 2] -= row["crop"][:2]
            if max(np.max(np.abs(C-ex["C"])), np.max(np.abs(R-ex["R"])), np.max(np.abs(K-target_K))) > 1e-3:
                raise ValueError(f"V4/P12 camera frame mismatch: {key}/{name}")
            uv, d = projection(dict(C=C, R=R, K=K), new_host["xyz"])
            h, w = a["rgb"].shape[:2]
            entry = dict(row)
            entry["coverage"] = float(np.mean((d > 0) & np.all((uv >= 0) & (uv < [w,h]), axis=1)))
        (folder / row["file"]).symlink_to(source)
        output.append(entry)
    return output

def stage_area(key, folder, m):
    from core import a_frames
    from observations import depth
    cfg, frames = a_frames()
    source_names = {Path(v["file"]).name for v in frames.values()}
    droot = Path(cfg["dense"]).expanduser()
    base = m["xyz"]
    center = (base.max(0) + base.min(0)) / 2
    options = []
    for frame in read(P12 / "buildings/obs/a_full/cameras.json"):
        if frame["role"] != "modeling" or frame["name"] not in source_names:
            raise ValueError("unapproved area camera")
        frame.update({k: np.asarray(frame[k], float) for k in ("C", "R", "K")})
        uv, d = projection(frame, base)
        h,w = frame["shape"]
        if d.min() < 1 or not np.isfinite(uv).all():
            continue
        p, q = uv.min(0), uv.max(0)
        lo = np.maximum(np.floor(p-30).astype(int), 0)
        hi = np.minimum(np.ceil(q+30).astype(int), [w,h])
        width, height = hi-lo
        coverage = float(np.mean(np.all((uv >= 0) & (uv < [w,h]), axis=1)))
        if width < 120 or height < 130 or coverage < .60:
            continue
        direction = frame["C"]-center
        direction /= np.linalg.norm(direction)
        quality = (width * height)**.5 * coverage**2
        options.append((quality, frame, (*lo,*hi), direction, coverage))
    if len(options) < 4:
        raise ValueError("insufficient train camera coverage")
    chosen = []
    while options and len(chosen) < 14:
        def value(s):
            separation = min((1-float(s[3] @ c[3]) for c in chosen), default=1)
            return s[0] * (.22 + min(1., 2.5*separation))
        item = max(options, key=value)
        options = [s for s in options if s[1]["name"] != item[1]["name"]]
        chosen.append(item)
    out = []
    for _, frame, (x,y,u,v), direction, coverage in chosen:
        source = droot / "images" / frame["name"]
        rgb = cv2.imread(str(source), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if rgb is None or list(rgb.shape[:2]) != frame["shape"]:
            raise ValueError("bad unsealed image and camera shape")
        sub = rgb[y:v,x:u]
        z = depth(frame)[y:v,x:u]
        K = frame["K"].copy()
        K[:2,2] -= [x,y]
        i = frame["sequence"]
        f = folder / f"{i:05}.npz"
        np.savez_compressed(f, rgb=sub, z=z, K=K, R=frame["R"], C=frame["C"], shape=sub.shape[:2])
        out.append(dict(i=i, name=frame["name"], dir=direction,
                        crop=[x,y,u,v], file=f.name, sha=sha(f), coverage=coverage,
                        source={"image":sha(source),"depth":frame["sha256"],"roles":"a_full train manifest"}))
    return sorted(out, key=lambda r:r["i"])

def stage():
    receipt = P12 / "revision2/takeover_r5/evidence/stage2_receipt.json"
    hosts = read(receipt)["sites"]
    overall = {"stage2_receipt": sha(receipt), "cases": {}}
    for key in CASE_KEYS:
        site, bid = key.split("/")
        source = SOURCE / (key+".npz")
        digest = sha(source)
        if hosts[site]["planes"][bid]["source_sha"] != digest:
            raise ValueError(f"current sealed host drift: {key}")
        folder = camera_folder(key)
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / "frames.json"
        if not target.exists():
            frames = stage_area(key, folder, host(key)) if site == "a_full" else stage_legacy(key, folder, host(key))
            save(target, dict(key=key, host_sha=digest, view_role="approved modeling", frames=frames))
        info = read(target)
        assert info["host_sha"] == digest
        overall["cases"][key] = dict(cameras=len(info["frames"]), frames_sha=sha(target), host_sha=digest)
        print(key, len(info["frames"]), flush=True)
    save(ROOT / "inputs/frozen.json", overall)

if __name__ == "__main__":
    stage()
