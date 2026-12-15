"""Orthographic building surveys from original, train-only, first-hit photographs.

Project registered 3-D facade samples into multiple sectors. Keep the exact
source face and the winning unaltered pixel per sector, rather than baking
unseen area or assuming every vertical face is a window.
"""

import argparse
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scratch.m3.refine import appearance, geometry
from scratch.m3.photo_surface import project
from scratch.m3.train_workspace import digest
from scratch.m3.rf.solve import load_json, publish
from scratch.m4 import holdout
from scratch.m4.building import survey
from scratch.m4.vehicle import tracks


def axes(index, frame):
    rot = np.asarray(frame["rotation"])
    if (
        index not in range(4)
        or not np.allclose(rot @ rot.T, np.eye(3))
        or not np.isclose(np.linalg.det(rot), 1)
    ):
        raise ValueError("invalid orthographic frame")
    forward = rot[index % 2] * (1 if index < 2 else -1)
    z = np.array([0.0, 0.0, 1.0])
    right = np.cross(z, forward)
    return np.stack([right, z, forward])


def raster(index, frame, src, rt, opt):
    base = axes(index, frame)
    xyz = src["v"][np.unique(src["f"][src["body"]])]
    view = xyz @ base.T
    xmin, zmin = view[:, :2].min(0) - opt["padding_m"]
    xmax, zmax = view[:, :2].max(0) + opt["padding_m"]
    plane = view[:, 2].max() + opt["stand_off_m"]
    step = opt["step_m"]
    if step <= 0 or opt["stand_off_m"] <= 0:
        raise ValueError("invalid scale")
    w, h = int(np.ceil((xmax - xmin) / step)), int(np.ceil((zmax - zmin) / step))
    if w * h > opt["max_pixels"]:
        raise ValueError("facade resolution outside memory budget")
    y, x = np.indices((h, w))
    origin = (
        np.stack(
            [xmin + (x + 0.5) * step, zmax - (y + 0.5) * step, np.full((h, w), plane)],
            -1,
        )
        @ base
    )
    rays = np.concatenate([origin, np.broadcast_to(-base[2], origin.shape)], axis=2)
    idx, t = holdout.cast(rt, np.ascontiguousarray(rays.reshape(-1, 6), "f"))
    ids = idx.reshape(h, w)
    positive = np.isin(ids, src["fid"][src["body"]])
    points = origin[positive] - t.reshape(h, w)[positive, None] * base[2]
    normal = np.zeros_like(points)
    local = np.searchsorted(src["fid"], ids[positive])
    tri = src["v"][src["f"][local]].astype(float)
    normal[:] = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    facing = abs(normal @ base[2]) >= opt["min_facing"]
    candidate = positive.copy()
    candidate[positive] = src["facade"][local] & facing
    meta = dict(
        axis=base.tolist(), left=xmin, top=zmax, plane=plane, step=step, index=index
    )
    return (
        dict(
            face=np.where(positive, ids, -1).astype("i4"),
            candidate=candidate,
            depth=np.where(positive, t.reshape(h, w), np.nan).astype("f"),
        ),
        points,
        normal,
        base,
        meta,
    )


def cameras(cam, p, n, base, opt):
    c = cam[2]
    delta = c - p
    dist = np.linalg.norm(delta, axis=1)
    unit = delta / np.maximum(dist[:, None], 1.0e-7)
    toward = unit @ base[2]
    inc = abs((unit * n).sum(1))
    uv, mask = project(p, cam)
    mask &= (
        (dist < opt["max_view_distance"])
        & (toward > opt["min_projection_cos"])
        & (inc > opt["min_face_incidence"])
    )
    idx = np.flatnonzero(mask)
    score = (toward[idx] * inc[idx] ** 2) / dist[idx]
    angle = np.degrees(np.arctan2(unit[idx] @ base[0], toward[idx]))
    bins = np.searchsorted(opt["sector_boundaries_deg"], angle)
    return idx, uv[idx], score, bins


def choose(cams, p, n, base, opt):
    stride = max(1, int(np.ceil(len(p) / opt["selection_subset"])))
    rank = []
    sectors = len(opt["sector_boundaries_deg"]) + 1
    for cam in cams:
        ix, _, score, bins = cameras(cam, p[::stride], n[::stride], base, opt)
        if len(ix):
            rank.append(
                (
                    float(score.sum()),
                    cam[0],
                    np.bincount(bins, weights=score, minlength=sectors),
                )
            )
    if not rank:
        return []
    rank.sort(key=lambda v: (-v[0], v[1]))
    scores = np.stack([s for _, _, s in rank])
    # Alternate directional support with total coverage. Never fabricate an angle.
    prior = np.zeros(sectors)
    ids = []
    while len(ids) < min(len(rank), opt["max_frames_per_side"]):
        d = (scores / (1 + prior)).sum(1)
        d[ids] = -1
        i = int(d.argmax())
        ids.append(i)
        prior += scores[i] / max(1.0e-8, rank[0][0]) * 2.0
    return [rank[i][1] for i in ids]


def color(data, points, normals, base, rt, cams, fetch, opt):
    sh = data["face"].shape
    positive = data["face"] >= 0
    face = data["face"][positive]
    k = len(opt["sector_boundaries_deg"]) + 1
    quality = np.zeros((len(points), k), "f")
    colors = np.zeros((len(points), k, 3), "u1")
    sources = np.full((len(points), k), -1, "i4")
    views = np.zeros(len(points), "u2")
    selected = choose(cams.values(), points, normals, base, opt)
    records = []
    for gi in selected:
        cam = cams[gi]
        c = cam[2]
        ix, uv, score, bins = cameras(cam, points, normals, base, opt)
        rays = np.c_[np.broadcast_to(c, (len(ix), 3)), points[ix] - c]
        ids, _ = holdout.cast(rt, rays.astype("f"))
        ok = ids == face[ix]
        views[ix[ok]] += 1
        use = ok & (score > quality[ix, bins])
        if not use.any():
            continue
        pos = ix[use]
        sec = bins[use]
        image = fetch(gi)
        pix = np.floor(uv[use] / opt["downsample"]).astype(int)
        colors[pos, sec] = image[pix[:, 1], pix[:, 0]]
        quality[pos, sec] = score[use]
        sources[pos, sec] = gi
        records.append(dict(gi=gi, visible=int(ok.sum()), updated=len(pos)))

    def grid(val, fill):
        out = np.full(sh + val.shape[1:], fill, val.dtype)
        out[positive] = val
        return out

    best = quality.argmax(1)
    take = np.arange(len(points))
    data.update(
        bgr=grid(colors[take, best], 0),
        gi=grid(sources[take, best], -1),
        sector_bgr=grid(colors, 0),
        sector_gi=grid(sources, -1),
        views=grid(views, 0),
    )
    if (
        np.any((data["views"] > 0) != (data["gi"] >= 0))
        or ((sources >= 0).sum(1) > views).any()
    ):
        raise ValueError("invalid source observation")
    return records


def backproject(meta, row, col, depth):
    z = meta["top"] - (row + 0.5) * meta["step"]
    x = meta["left"] + (col + 0.5) * meta["step"]
    return np.stack([x, z, meta["plane"] - depth], axis=-1) @ np.asarray(meta["axis"])


def run(root, folder, table, options, out):
    from common import load_config

    b, _ = holdout.load_scene(root)
    info, src = survey.load(root, folder, b)
    rt = geometry.scene(b.v, b.f)
    cams, poses, seg = tracks.table_for(root, table)
    photos = Path(load_config()["project"]["photo_root"])
    receipts = load_json(seg / "index.json")["receipts"]
    opt = load_json(options)
    cv2.setNumThreads(1)

    @lru_cache(maxsize=3)
    def fetch(gi):
        return appearance.bound_image(
            photos, seg, receipts, cams[gi], opt["downsample"]
        )

    out.mkdir(exist_ok=False, parents=True)
    sides = []
    for side in range(4):
        data, p, n, base, record = raster(side, info["frame"], src, rt, opt)
        key = data["face"] >= 0
        y, x = np.nonzero(key)
        if not np.allclose(
            backproject(record, y, x, data["depth"][key]), p, atol=3e-5, rtol=0
        ):
            raise ValueError("facade coordinate drift")
        seen = color(data, p, n, base, rt, cams, fetch, opt)
        q = out / f"side_{side}.npz"
        np.savez_compressed(q, **data)
        img = out / f"side_{side}.png"
        if not cv2.imwrite(str(img), data["bgr"]):
            raise OSError(img)
        nv = (data["sector_gi"] >= 0).sum(2)
        result = dict(
            body=int(key.sum()),
            vertical=int(data["candidate"].sum()),
            textured=int((data["gi"] >= 0).sum()),
            multi_vertical=int(((nv >= 2) & data["candidate"]).sum()),
        )
        record.update(
            observations=seen, summary=result, sha256=digest(q), png=digest(img)
        )
        sides.append(record)
        print("side", side, result, flush=True)
    publish(
        out / "facades.json",
        dict(
            survey=digest(folder / "survey.json"),
            frames=digest(table),
            poses=poses,
            code=digest(Path(__file__)),
            options=opt,
            sides=sides,
            note="Orthographic samples, not planar replacements. Missing source pixels are transparent in use and black on diagnostic plates.",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["root", "folder", "table", "options", "out"]:
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
