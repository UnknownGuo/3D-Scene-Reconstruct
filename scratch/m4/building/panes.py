"""Compare train-view window hypotheses without changing the macro labels.

Only observed triangles already owned by the building's facade can be
tagged, in whole faces. Three nested proposals separate detector support,
cross-sector agreement and a repeated vertical module. The last one
deliberately misses isolated windows. Never infer a void or a pane thickness.
"""

import argparse
from pathlib import Path
import cv2
import numpy as np
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest
from scratch.m4 import holdout
from scratch.m4.building import survey, windows

NAMES = ("single", "separated", "repeated")


def repeat_mask(boxes, step, opt):
    if not boxes:
        return []
    b = np.array([o["box"] for o in boxes], float) * step
    size = b[:, 2:] - b[:, :2]
    center = (b[:, 2:] + b[:, :2]) * 0.5
    d = abs(center[:, None, :] - center[None, :, :])
    scale = np.minimum(size[:, None, :], size[None, :, :])
    ratio = scale / np.maximum(size[:, None, :], size[None, :, :])
    similar = (ratio >= [opt["min_width_ratio"], opt["min_height_ratio"]]).all(2)
    close = d[:, :, 0] <= np.maximum(
        opt["alignment_m"], scale[:, :, 0] * opt["alignment"]
    )
    floor = (d[:, :, 1] >= opt["floor_min"]) & (d[:, :, 1] <= opt["floor_max"])
    return (similar & close & floor).any(1)


def interiors(boxes, shape, opt):
    mask = np.zeros(shape, bool)
    for item in boxes:
        x, y, r, b = item["box"]
        dy, dx = np.rint(np.asarray([b - y, r - x]) * opt["inset"]).astype(int)
        if item["score"] >= opt["min_score"]:
            mask[y + dy : b - dy, x + dx : r - dx] = True
    return mask


def evidence(z, record, step, opt):
    panel = record["views"]
    gi = z["sector_gi"]
    wall = z["candidate"]
    if [v["sector"] for v in panel] != list(range(-1, gi.shape[2])):
        raise ValueError("invalid angular samples")
    primary = panel[0]["windows"]
    single = interiors(primary, wall.shape, opt) & wall & (z["gi"] >= 0)
    repeat = repeat_mask(primary, step, opt)
    aligned = interiors(
        [w for w, ok in zip(primary, repeat, strict=True) if ok], wall.shape, opt
    )
    votes = np.stack(
        [interiors(v["windows"], wall.shape, opt) for v in panel[1:]], axis=2
    ) & (gi >= 0)
    bins = np.arange(gi.shape[2])
    diff = np.max(np.where(votes, bins, -1), axis=2) - np.min(
        np.where(votes, bins, len(bins)), axis=2
    )
    many = votes.sum(2)
    multi = (
        single & (many >= opt["min_sector_votes"]) & (diff >= opt["min_bin_distance"])
    )
    multi &= many >= opt["min_direction_fraction"] * (gi >= 0).sum(2)
    # Only the strongest pair of separated sectors is needed, but never count
    # a camera twice in two different sectors for the same 3-D point.
    ids = gi[multi]
    if len(ids):
        order = np.sort(ids, axis=1)
        if np.any((order[:, :-1] >= 0) & (np.diff(order, axis=1) == 0)):
            raise ValueError("duplicated camera in a multi-sector vote")
    return np.stack([single, multi, multi & aligned], axis=2)


def aggregate(src, grids, opt):
    count = np.zeros(len(src["fid"]), np.int64)
    support = np.zeros((len(count), len(NAMES)), np.int64)
    side = np.full(len(count), -1, "i1")
    allowed = src["body"] & src["facade"] & (src["evidence"] == 1)
    for k, (fid, wall, proposals) in enumerate(grids):
        if proposals.shape != wall.shape + (len(NAMES),) or np.any(
            proposals & ~wall[:, :, None]
        ):
            raise ValueError("off-wall votes")
        here = fid[wall]
        index = np.searchsorted(src["fid"], here)
        if np.any(index >= len(count)) or not np.array_equal(src["fid"][index], here):
            raise ValueError("unknown face")
        full = np.bincount(index, minlength=len(count))
        update = (full > count) & allowed
        count[update] = full[update]
        side[update] = k
        tally = proposals[wall]
        for j in range(len(NAMES)):
            support[update, j] = np.bincount(index[tally[:, j]], minlength=len(count))[
                update
            ]
    tags = (count[:, None] >= opt["min_cells"]) & (
        support >= count[:, None] * opt["min_face_fraction"]
    )
    if np.any(tags[~allowed]) or np.any(tags[:, 1:] & ~tags[:, :-1]):
        raise ValueError("invalid nested candidates")
    return dict(
        fid=src["fid"],
        count=count,
        side=side,
        pixels=support,
        tags=tags,
        eligible=allowed,
    )


def run(root, folder, boxes, options, out):
    b, _ = holdout.load_scene(root)
    data, src = survey.load(root, folder, b)
    det = load_json(boxes / "boxes.json")
    if (
        det["code"] != digest(Path(windows.__file__))
        or det["facades"] != digest(folder / "photos/facades.json")
        or len(det["sides"]) != 4
    ):
        raise ValueError("stale window inference")
    opt = load_json(options)

    def sides():
        for i, rec in enumerate(det["sides"]):
            z, desc = windows.read(folder, i)
            if rec["source"] != desc["sha256"] or rec["side"] != i:
                raise ValueError("different 3D sampling")
            yield z["face"], z["candidate"], evidence(z, rec, desc["step"], opt)

    result = aggregate(src, sides(), opt)
    xyz = src["v"][src["f"]].astype(float)
    area = 0.5 * np.linalg.norm(
        np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]), axis=1
    )
    out.mkdir(exist_ok=False, parents=True)
    np.savez_compressed(out / "faces.npz", **result)
    metric = {}
    for key, sel in zip(
        ("eligible", *NAMES), [result["eligible"], *result["tags"].T], strict=True
    ):
        metric[key] = dict(
            faces=int(sel.sum()),
            area_m2=float(area[sel].sum()),
            by_side=[float(area[sel & (result["side"] == i)].sum()) for i in range(4)],
        )
    images = []
    for side in range(4):
        z, _ = windows.read(folder, side)
        raw = z["bgr"]
        col = raw.copy()
        classes = np.zeros(raw.shape[:2], "u1")
        for j, c in enumerate(([135, 124, 239], [25, 195, 235], [224, 222, 52])):
            idx = np.isin(z["face"], src["fid"][result["tags"][:, j]])
            col[idx] = raw[idx] * 0.34 + np.array(c) * 0.66
            classes[idx] = j + 1
        img = out / f"view_{side}.jpg"
        if not cv2.imwrite(str(img), np.hstack([raw, col])):
            raise IOError(img)
        images.append(digest(img))
    record = dict(
        metrics=metric,
        order=list(NAMES),
        options=opt,
        images=images,
        windows=digest(boxes / "boxes.json"),
        survey=digest(folder / "survey.json"),
        code=digest(Path(__file__)),
        source=data["source"],
        result=digest(out / "faces.npz"),
        note="Projected potential window regions only. No spectral or material truth, no physical opening, no relabelled macro surfaces.",
    )
    publish(out / "panes.json", record)
    print(metric, flush=True)


def load(folder, out):
    d = load_json(out / "panes.json")
    if (
        d["survey"] != digest(folder / "survey.json")
        or d["source"] != digest(folder / "source.npz")
        or d["code"] != digest(Path(__file__))
        or d["result"] != digest(out / "faces.npz")
        or d["order"] != list(NAMES)
    ):
        raise ValueError("changed facade selection")
    with np.load(out / "faces.npz") as z:
        a = dict(z)
    if np.any(a["tags"][~a["eligible"]]) or np.any(
        a["tags"][:, 1:] & ~a["tags"][:, :-1]
    ):
        raise ValueError("corrupt window regions")
    return d, a


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "folder", "boxes", "options", "out"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
