"""Select well spaced, registered training crops of a measured facade.

Use the original perspective and rotate about the optical axis to put up
near vertical. No depth warping, compositing, completion or contrast edits.
For each face, transfer seven interior locations and test visibility on the
whole scene. The resulting crop is for appearance evidence, not geometry.
"""

import argparse
from pathlib import Path
import cv2
import numpy as np

from scratch.m3.photo_surface import project
from scratch.m3.refine import appearance, geometry
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest
from scratch.m4 import holdout
from scratch.m4.building import survey
from scratch.m4.vehicle import tracks


def samples(tri):
    weights = np.array(
        [
            [1 / 3] * 3,
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
            [0.45, 0.45, 0.1],
            [0.45, 0.1, 0.45],
            [0.1, 0.45, 0.45],
        ]
    )
    return np.einsum("ki,nij->nkj", weights, tri)


def test(points, face, normals, cam, rt, opt):
    p = points.reshape(-1, 3)
    nc = points.shape[1]
    uv, inside = project(p, cam)
    direction = cam[2] - p
    dist = np.linalg.norm(direction, axis=1)
    direction /= np.maximum(dist[:, None], 1.0e-7)
    cos = np.abs(np.einsum("ni,ni->n", np.repeat(normals, nc, axis=0), direction))
    mpp = dist / np.diag(cam[4])[:2].mean()
    good = (
        inside
        & (cos >= opt["cos_min"])
        & (mpp <= opt["mpp_max"])
        & (np.minimum(uv, cam[-1] - uv).min(1) >= opt["border_px"])
    )
    ix = np.flatnonzero(good)
    if len(ix):
        f, _ = holdout.cast(
            rt, np.c_[np.broadcast_to(cam[2], (len(ix), 3)), -direction[ix]].astype("f")
        )
        good[ix] = f == face[ix // nc]
    a = good.reshape(-1, nc)
    return a, uv.reshape(-1, nc, 2), cos[::nc], mpp[::nc]


def select(visibility, unit, quality, area, opt):
    """Discount already-covered points and near-duplicate viewing directions."""
    n, p = visibility.shape
    if not n:
        return []
    if (
        unit.shape != (n, 3)
        or area.shape != (p,)
        or quality.shape != (n, p)
        or not np.allclose(np.linalg.norm(unit, axis=1), 1.0)
    ):
        raise ValueError("bad visibility table")
    existing = np.zeros(p, int)
    ok = visibility.copy()
    parallel = (unit @ unit.T) > np.cos(np.radians(opt["view_separation_degrees"]))
    ids = []
    while len(ids) < min(n, opt["max_cameras"]):
        useful = ok & (existing < opt["target_cameras"])[None]
        score = (useful * quality) @ (area / (existing + 1))
        marginal = useful @ area
        score[marginal < opt["minimum_marginal_m2"]] = 0.0
        k = int(score.argmax())
        if score[k] <= 0:
            break
        ids.append(k)
        existing += useful[k]
        ok[parallel[k]] &= ~visibility[k]
        ok[k] = False
    return ids


def plan(tri, area, normals, face, cams, rt, opt):
    center = tri.mean(1)
    rng = np.random.default_rng(opt["seed"])
    ix = rng.choice(
        len(tri), size=opt["probe_faces"], replace=True, p=area / area.sum()
    )
    p = center[ix, None, :]
    anchor = np.average(center, axis=0, weights=area)
    rows = []
    for gi, cam in sorted(cams.items()):
        visible, _, cos, mpp = test(p, face[ix], normals[ix], cam, rt, opt)
        if visible.mean() * area.sum() >= opt["probe_min_area_m2"]:
            delta = cam[2] - anchor
            quality = cos**2 / np.maximum(mpp, 0.0001)
            rows.append((gi, visible[:, 0], delta / np.linalg.norm(delta), quality))
    if not rows:
        return []
    keys, mask, unit, quality = zip(*rows, strict=True)
    order = select(
        np.stack(mask),
        np.stack(unit),
        np.stack(quality),
        np.full(len(ix), area.sum() / len(ix)),
        opt,
    )
    return [keys[j] for j in order]


def upright(centers, cam, pixels, mpp, opt):
    # Estimate roll using the 3-D up direction around actual visible samples.
    p = centers[:: max(1, len(centers) // 500)]
    a, inside = project(p, cam)
    c, ok = project(p + [0.0, 0.0, 1.0], cam)
    if not (inside & ok).any():
        raise ValueError("cannot determine screen up")
    up = np.median((c - a)[inside & ok], 0)
    if np.linalg.norm(up) <= 1.0e-7:
        raise ValueError("undefined roll")
    x, y = up / np.linalg.norm(up)
    rot = np.array([[-y, x], [-x, -y]])
    bound = pixels @ rot.T
    border = opt["context_m"] / float(np.median(mpp))
    start = bound.min(0) - border
    extent = bound.max(0) + border - start
    scale = min(
        1.0,
        opt["long_edge_px"] / extent.max(),
        np.sqrt(opt["pixel_budget"] / extent.prod()),
    )
    size = np.ceil(extent * scale).astype(int)
    return np.column_stack([rot, -start]) * scale, size


def apply(q, affine):
    return q @ affine[:, :2].T + affine[:, 2]


def run(root, folder, table, options, out):
    from common import load_config

    b, _ = holdout.load_scene(root)
    record, src = survey.load(root, folder, b)
    cams, poses, seg = tracks.table_for(root, table)
    photos = Path(load_config()["project"]["photo_root"])
    receipts = load_json(seg / "index.json")["receipts"]
    opt = load_json(options)
    cv2.setNumThreads(1)
    sel = src["body"] & src["facade"] & (src["evidence"] == 1)
    face = src["fid"][sel]
    tri = src["v"][src["f"][sel]].astype(float)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(n, axis=1) * 0.5
    n /= area[:, None] * 2
    rt = geometry.scene(b.v, b.f)
    order = plan(tri, area, n, face, cams, rt, opt)
    pts = samples(tri)
    out.mkdir(exist_ok=False, parents=True)
    per_view = []
    counts = np.zeros(len(tri), int)
    for gi in order:
        cam = cams[gi]
        visible, uv, cos, mpp = test(pts, face, n, cam, rt, opt)
        sel = visible[:, 0]
        counts += sel
        affine, size = upright(pts[sel, 0], cam, uv[visible], mpp[sel], opt)
        pic = appearance.bound_image(photos, seg, receipts, cam, 1)
        # Calibrated pixel coordinates refer to pixel centres at half offsets.
        trans = affine.copy()
        trans[:, 2] += affine[:, :2] @ np.array([0.5, 0.5]) - 0.5
        patch = cv2.warpAffine(
            pic, trans, tuple(size), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0)
        )
        del pic
        q = apply(uv[sel], affine)
        if not ((q[visible[sel]] >= 0) & (q[visible[sel]] < size)).all():
            raise ValueError("affine bounds")
        f = out / f"v{gi}.npz"
        image = f.with_suffix(".png")
        if not cv2.imwrite(str(image), patch):
            raise IOError(image)
        np.savez_compressed(
            f,
            fid=face[sel],
            uv=q.astype("f"),
            valid=visible[sel],
            incidence=cos[sel],
            mpp=mpp[sel] / np.linalg.norm(affine[0, :2]),
            camera=cam[2],
            affine=affine,
        )
        per_view.append(
            dict(
                gi=gi,
                sha256=digest(f),
                photo=digest(image),
                seen_m2=float(area[sel].sum()),
                size=size.tolist(),
            )
        )
        print(gi, sel.sum(), size, round(area[sel].sum(), 1), flush=True)
    seen = [float(area[counts >= k].sum()) for k in (1, 2, 3)]
    publish(
        out / "panels.json",
        dict(
            options=opt,
            frames=digest(table),
            poses=poses,
            code=digest(Path(__file__)),
            survey=digest(folder / "survey.json"),
            source=record["source"],
            views=per_view,
            observed_m2=float(area.sum()),
            at_least_m2=seen,
            note="Coverage by one, two and three selected photos before angular pair checks. Unrepresented areas have no window evidence.",
        ),
    )
    print(len(order), "selected", seen, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "folder", "table", "options", "out"):
        p.add_argument(arg, type=Path)
    run(**vars(p.parse_args()))
