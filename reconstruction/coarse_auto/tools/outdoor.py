"""Convert a frozen outdoor job to coarse_auto inputs without accessing any photographs.

Use only registered model views. Regenerate missing point votes from geometric
depths and full instance masks, retaining the original point order. The upstream
object inventory and editable meshes remain inputs, not independent ground truth.
"""

import argparse
import hashlib
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from freeze import build, inside, load, sha

cv2.setNumThreads(1)


def require(value, message):
    if not value:
        raise ValueError(message)


def save(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, allow_nan=False, indent=1)


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def registered(source, views, plan, undistorted, semantic, depth):
    entries = source["files"]
    require(fingerprint(entries) == source["digest"], "changed model partition")
    roles = {r["name"]: r["role"] for r in entries}
    require(
        len(roles) == len(entries) and source["digest"] == plan["source"],
        "ambiguous model partition",
    )
    require(
        views
        and len(set(views)) == len(views)
        and all(
            re.fullmatch(r"[A-Za-z0-9_-]+\.[A-Za-z0-9]+", n) and roles.get(n) == "model"
            for n in views
        ),
        "unregistered or withheld camera",
    )
    require(len({Path(n).stem for n in views}) == len(views), "ambiguous mask names")
    require(
        views == plan["images"] == sorted(undistorted["images"]), "camera set mismatch"
    )
    for manifest in [semantic, depth]:
        require(
            sorted(t["name"] for t in manifest["frames"]) == views,
            "foreign or missing frame",
        )
    return {r["name"]: r for r in depth["frames"]}, {
        r["name"]: r["sha256"] for r in semantic["frames"]
    }


def cameras(folder, views, depths):
    import pycolmap

    rec = pycolmap.Reconstruction(folder)
    images = {im.name: im for im in rec.images.values() if im.has_pose}
    require(sorted(images) == views, "registered camera sequence")
    fs = []
    for n in views:
        im = images[n]
        cam = im.camera
        require(
            cam.model_name == "PINHOLE"
            and [cam.width, cam.height] == depths[n]["size"],
            "undistorted dimensions",
        )
        pose = im.cam_from_world()
        R = pose.rotation.matrix()
        t = pose.translation
        C = pose.inverse().translation
        require(np.allclose(R @ C + t, 0, atol=1e-6), "camera centre")
        fs.append(
            dict(
                name=n,
                R=R.tolist(),
                t=t.tolist(),
                center=C.tolist(),
                K=cam.calibration_matrix().tolist(),
                shape=[cam.height, cam.width],
            )
        )
    return fs


def read_depth(path, shape):
    with path.open("rb") as f:
        header = f.read(128).split(b"&", 3)
        require(
            len(header) == 4 and list(map(int, header[:3])) == [shape[1], shape[0], 1],
            "invalid depth shape",
        )
        start = f.tell() - len(header[3])
        require(f.seek(0, 2) == start + 4 * shape[0] * shape[1], "depth payload length")
        f.seek(start)
        return np.fromfile(f, "<f4").reshape(shape)


def unpack(m):
    return np.unpackbits(
        np.frombuffer(bytes.fromhex(m["data"]), np.uint8), count=m["w"] * m["h"]
    ).reshape(m["h"], m["w"])


def semantic_bits(shape, records):
    bits = np.zeros(shape, np.uint8)
    for d in records:
        if not d.get("mask"):
            continue
        m = d["mask"]
        x, y, w, h = map(m.get, "xywh")
        require(
            1 <= d["cid"] <= 7
            and 0 <= x < x + w <= shape[1]
            and 0 <= y < y + h <= shape[0],
            "invalid instance",
        )
        bits[y : y + h, x : x + w] |= unpack(m) << (d["cid"] - 1)
    return bits


def blocks(points, offset, shape, tile=8):
    # Tile only to accelerate culling. Never assign semantic evidence from cell labels.
    stride = (shape[1] + tile * 2 - 1) // (tile * 2)
    i = np.floor((points[:, 0].astype(float) - offset[0]) / tile).astype("i4")
    j = np.floor((points[:, 1].astype(float) - offset[1]) / tile).astype("i4")
    bins = i + stride * j
    order = np.argsort(bins, kind="stable").astype("i4")
    sizes = np.bincount(bins)
    ends = np.cumsum(sizes)
    starts = (ends - sizes)[sizes > 0]
    ends = ends[sizes > 0]
    q = np.ascontiguousarray(points[order])
    lo = np.minimum.reduceat(q, starts, axis=0).astype(float)
    hi = np.maximum.reduceat(q, starts, axis=0).astype(float)
    return q, order, starts, ends, (lo + hi) * 0.5, (hi - lo) * 0.5


def point_votes(index, counts, frame, D, bits):
    points, _, starts, ends, center, half = index
    K = np.asarray(frame["K"])
    M = (K @ frame["R"]).astype("f")
    b = (K @ frame["t"]).astype("f")
    h, w = D.shape
    # A frustum plane only rejects a whole tile when every point is outside.
    planes = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, w], [0, -1, h]], float)
    F = planes @ M
    keep = (
        (center @ F.T + half @ abs(F.T) + planes @ b)
        >= -0.001 * np.linalg.norm(F, axis=1)
    ).all(1)
    keys = np.flatnonzero(keep)
    if not len(keys):
        return
    # Bound temporary allocations even on nadir views covering the full domain.
    for part in np.array_split(
        keys, max(1, int(np.ceil((ends[keys] - starts[keys]).sum() / 1000000)))
    ):
        ids = np.concatenate([np.arange(starts[k], ends[k], dtype="i4") for k in part])
        uvz = points[ids] @ M.T + b
        z = uvz[:, 2]
        v = np.flatnonzero(
            (z > 0)
            & (uvz[:, 0] >= 0)
            & (uvz[:, 1] >= 0)
            & (uvz[:, 0] < w * z)
            & (uvz[:, 1] < h * z)
        )
        x, y = np.floor(uvz[v, :2] / z[v, None]).astype("i4").T
        x = x.clip(0, w - 1)
        y = y.clip(0, h - 1)
        dep = D[y, x]
        obs = bits[y, x]
        ok = (obs != 0) & (dep > 0) & (abs(dep - z[v]) <= 0.6)
        obs = obs[ok]
        ii = ids[v[ok]]
        for k in range(7):
            counts[ii[(obs & (1 << k)) != 0], k] += 1


def labels(counts, order):
    out = np.zeros(len(order), np.uint8)
    for begin in range(0, len(order), 500000):
        sl = slice(begin, begin + 500000)
        a = counts[sl]
        best = a.max(1)
        good = (best >= 2) & ((a == best[:, None]).sum(1) == 1)
        out[order[sl][good]] = 1 + a[good].argmax(1)
    return out


def vehicle_contours(frame, records, refs, offset):
    # Only use camera/object links already in the inventory. Projecting a centre
    # cannot turn a nearby unlinked detection into an observation.
    C = np.array(frame["center"])
    K = np.array(frame["K"])
    R = np.array(frame["R"])
    h, w = frame["shape"]
    eligible = defaultdict(list)
    for item in refs:
        p = K @ R @ (np.r_[item["center"], item["z"]] + offset - C)
        if p[2] <= 0:
            continue
        uv = p[:2] / p[2]
        if not (0 <= uv[0] < w and 0 <= uv[1] < h):
            continue
        pos = np.rint(uv).astype(int)
        hits = []
        for j, d in enumerate(records):
            if d["cid"] != 7 or not d.get("mask"):
                continue
            m = d["mask"]
            x, y, l, b = map(m.get, "xywh")
            if not (0 < x <= pos[0] < x + l < w and 0 < y <= pos[1] < y + b < h):
                continue
            mask = unpack(m)
            if mask[pos[1] - y, pos[0] - x] and "q" in m:
                hits.append((j, mask))
        if len(hits) != 1:
            continue
        j, mask = hits[0]
        m = records[j]["mask"]
        contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        origin = pos - [m["x"], m["y"]]
        contours = [
            a
            for a in contours
            if cv2.pointPolygonTest(a, tuple(origin.astype(float)), False) >= 0
            and cv2.contourArea(a) >= 65
        ]
        if len(contours) != 1:
            continue
        delta = contours[0][:, 0, :] - origin + 0.5
        size = max(2, int(np.ceil(np.max(abs(delta)) * 2.5)))
        # Exact inverse of the 336-pixel virtual crop in silhouettes.candidates.
        edge = (delta / size + 0.5) * 336 - 0.5
        eligible[j].append(
            dict(
                key=item["key"],
                name=frame["name"],
                outline=edge.tolist(),
                size=size,
                quality=float(m["q"]),
                detection=j,
            )
        )
    return [v[0] for v in eligible.values() if len(v) == 1]


def adapt(root, source, output, key):
    require(re.fullmatch(r"[A-Za-z0-9_-]+", key), "unsafe name")
    root = root.resolve()
    src = inside(root, source)
    out = inside(root, output)
    require(
        not out.is_relative_to(src) and not out.exists(),
        "use a new separate destination",
    )

    def rel(p):
        return str(p.resolve().relative_to(root))

    tracked = {}

    def record(k):
        p = inside(root, src / k)
        tracked[rel(p)] = sha(p)
        return p

    def read(k):
        return load(record(k + ".json"))

    domain = read("assembly/domain")
    rect = domain["extent"]
    extent = read("geometry/extent")
    require(extent["bounds"] == rect and extent["spacing"] == 0.5, "metric domain")
    offset = np.array([rect[0], rect[2], 0.0], float)
    names = domain["views"]
    split = read("source")
    plan = read("dense_plan")
    approved = read("undistorted")
    semantic = read("semantic")
    depths, seg = registered(split, names, plan, approved, semantic, read("depth"))
    require(plan["alignment"] == sha(record("alignment.json")), "alignment changed")
    require(semantic["source"] == fingerprint(read("masks/binding")), "mask binding")
    require(len(names) < 65536, "16-bit vote accumulator")
    for f in sorted((src / "mvs/sparse").glob("*.bin")):
        record(f.relative_to(src))
    fs = cameras(src / "mvs/sparse", names, depths)
    objects = read("assembly/inventory")
    refs = defaultdict(list)
    cars = []
    for item in objects:
        require(set(item.get("frames", [])) <= set(names), "unbound object support")
        if item["cls"] == "vehicle":
            rec = dict(
                key=item["id"],
                center=item["center"],
                z=0.5 * (item["bottom"] + item["top"]),
            )
            cars.append(rec)
            for n in sorted(set(item["frames"])):
                refs[n].append(rec)
    land = dict(np.load(record("assembly/land.npz")))
    mat = dict(np.load(record("assembly/materials.npz")))
    shape = land["src"].shape
    require(
        list(shape) == extent["shape"] and mat["counts"].shape == (*shape, 14),
        "grid/evidence alignment",
    )
    require(
        mat["direct"].dtype == bool
        and not np.any(mat["direct"] & ((land["src"] != 1) | (land["cls"] != 2))),
        "invalid direct road",
    )
    land.update(road_direct=mat["direct"], material_source=mat["reason"])
    cloud = record("geometry/legacy_masks/votes.npz")
    with np.load(cloud) as raw:
        points = raw["xyz"]
        require(
            points.shape == (extent["points"] - extent["excluded"], 3)
            and np.isfinite(points).all(),
            "invalid cloud",
        )
        require(len(raw["indices"]) == len(points), "invalid point indices")
    cells = np.floor((points[:, :2].astype(float) - offset[:2]) * 2).astype("i4")
    require(
        np.all((cells >= 0) & (cells < np.array(shape[::-1]))), "point outside domain"
    )
    num = np.load(record("assembly/grid.npz"))["num"]
    require(
        np.array_equal(
            np.bincount(cells[:, 0] + shape[1] * cells[:, 1], minlength=num.size),
            num.ravel(),
        ),
        "cloud and grid disagree",
    )
    del cells
    a = out / "assembly"
    a.mkdir(parents=True)
    for file in [
        "inventory.json",
        "domain.json",
        "grid.npz",
        "plane.npz",
        "built.npy",
        "water.npz",
        "Scene.blend",
    ]:
        shutil.copyfile(
            record("assembly/" + file),
            a / ("V5.blend" if file == "Scene.blend" else file),
        )
    np.savez_compressed(a / "land.npz", **land)
    np.savez_compressed(
        a / "material_views.npz", evidence=mat["counts"], rgb=mat["rgb"]
    )
    save(
        out / "site.json",
        dict(block_rect_xy_m_local=rect, resolution=dict(terrain_grid_m=0.5)),
    )
    save(
        out / "split.json",
        dict(
            rect_xy_m=rect, photos=[dict(group="modeling", rel_path=n) for n in names]
        ),
    )
    save(out / "geometry.json", dict(frames=fs))
    save(a / "proposal_index.json", cars)
    print(
        "Validated",
        key,
        len(points),
        "fused points,",
        len(fs),
        "registered model frames",
        flush=True,
    )
    index = blocks(points, offset, shape)
    votes = np.zeros((len(points), 7), dtype="u2")
    del points
    masks = []
    mask_dir = inside(root, src / "masks")
    depth_dir = inside(root, src / "mvs/stereo/depth_maps")
    for j, frame in enumerate(fs):
        n = frame["name"]
        dp = inside(root, depth_dir / (n + ".geometric.bin"))
        mp = inside(root, mask_dir / (Path(n).stem + ".npz"))
        require(
            sha(dp) == depths[n]["z_sha"] and sha(mp) == seg[n],
            "changed registered geometry " + n,
        )
        with np.load(mp) as m:
            require(
                str(m["name"]) == n
                and str(m["input_sha"]) == approved["images"][n]
                and str(m["binding"]) == semantic["source"]
                and list(m["rgb_shape"][:2]) == frame["shape"],
                "mask metadata " + n,
            )
            records = json.loads(str(m["dets"]))
        bits = semantic_bits(frame["shape"], records)
        point_votes(index, votes, frame, read_depth(dp, frame["shape"]), bits)
        if n in refs:
            masks.extend(vehicle_contours(frame, records, refs[n], offset))
        if j % 50 == 0:
            print(key, "votes", j + 1, "/", len(fs), flush=True)
    lab = labels(votes, index[1])
    del votes, index
    np.savez_compressed(a / "evidence.npz", labels=lab)
    save(a / "car_masks.json", masks)
    rec = dict(
        id=key,
        config=rel(out / "site.json"),
        split=rel(out / "split.json"),
        assembly=rel(a),
        geometry=rel(out / "geometry.json"),
        cloud=rel(cloud),
        masks=rel(mask_dir),
        depth=rel(depth_dir),
    )
    report = dict(
        registered=len(fs),
        model_partition=sum(r["role"] == "model" for r in split["files"]),
        excluded_from_model=sum(r["role"] != "model" for r in split["files"]),
        points=len(lab),
        semantic_votes=np.bincount(lab, minlength=8).tolist(),
        car_contours=len(masks),
        linked_cars=len({m["key"] for m in masks}),
        inventory=len(objects),
    )
    require(
        all(sha(root / k) == v for k, v in tracked.items()),
        "source changed during adaptation",
    )
    print(key, report, flush=True)
    return rec, dict(source_files=tracked, counts=report), seg, depths


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("source", help="relative path to a completed outdoor job")
    p.add_argument("out", help="new private staging directory under root")
    p.add_argument("--id", required=True)
    p.add_argument("--templates", default="assets/vehicles")
    args = p.parse_args()
    root = args.root.resolve()
    out = inside(root, args.out)
    rec, proof, masks, dep = adapt(root, args.source, args.out, args.id)
    recipe = dict(templates=args.templates, scenes=[rec])
    frozen = build(root, recipe)
    for row in frozen["scenes"][0]["frames"]:
        n = row["name"]
        require(
            frozen["files"][row["depth"]] == dep[n]["z_sha"]
            and frozen["files"][row["mask"]] == masks[n],
            "unbound frozen view",
        )
    save(out / "recipe.json", recipe)
    save(out / "provenance.json", proof)
    save(out / "outdoor.lock.json", frozen)


if __name__ == "__main__":
    main()
