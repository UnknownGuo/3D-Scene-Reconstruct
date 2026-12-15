"""Validate canopy candidates on the original train frames after occlusion testing."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from scratch.m3.photo_surface import cameras, project
from scratch.m3.qa.scene_bundle import read, frame_table
from scratch.m3.refine import canopy
from scratch.m3.refine.geometry import scene
from scratch.m3.train_workspace import digest


def bound_image(root, seg, receipts, cam, reduction):
    gi, name, *_, wh = cam
    ref = seg / "A" / f"seg_{gi}.done.json"
    if digest(ref) != receipts[f"seg_{gi}"]:
        raise ValueError("changed inference receipt")
    meta = json.loads(ref.read_text())
    if (
        meta["status"] != "complete"
        or gi % 5 == 0
        or meta["image"] != name
        or meta["global_index"] != gi
        or not (root / name).resolve().is_relative_to(root.resolve())
    ):
        raise ValueError("not a training image")
    raw = (root / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != meta["source_sha256"]:
        raise ValueError("training photo changed")
    mode = {
        1: cv2.IMREAD_COLOR,
        2: cv2.IMREAD_REDUCED_COLOR_2,
        4: cv2.IMREAD_REDUCED_COLOR_4,
        8: cv2.IMREAD_REDUCED_COLOR_8,
    }[reduction]
    image = cv2.imdecode(
        np.frombuffer(raw, np.uint8), mode | cv2.IMREAD_IGNORE_ORIENTATION
    )
    if image is None or not np.array_equal(
        image.shape[1::-1], (wh + reduction - 1) // reduction
    ):
        raise ValueError("image dimension mismatch")
    return image


def supported(total, votes, sector, opts):
    if (
        np.any(votes > total)
        or np.any(votes < 0)
        or np.any(sector > votes)
        or opts["min_views"] < 1
        or not (0 < opts["min_fraction"] <= 1)
    ):
        raise ValueError("invalid photo statistics")
    return (
        (total >= opts["min_views"])
        & (votes >= opts["min_positive"])
        & (votes >= opts["min_fraction"] * total)
        & (sector >= opts["min_sector_count"])
    )


def sample(img, pix, radius):
    y, x = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    p = pix[:, None, :] + np.column_stack([x.ravel(), y.ravel()])[None]
    if np.any(p < 0) or not (p < np.array(img.shape[1::-1])).all():
        raise ValueError("outside image")
    rgb = img[p[:, :, 1], p[:, :, 0], ::-1]
    return np.median(rgb, axis=1)


def inspect(rt, pts, normals, cams, root, seg, opts):
    receipts = json.loads((seg / "index.json").read_text())["receipts"]
    tree = cKDTree(pts)
    count = np.zeros(len(pts), np.uint16)
    vote = np.zeros_like(count)
    first = np.full((len(pts), 2), -1, np.int32)
    step = float(opts["sector_deg"])
    if not 30 <= step <= 180 or 360 % step:
        raise ValueError("bad sector count")
    sectors = np.zeros((len(pts), int(360 / step) + 1), bool)
    inspected = []
    for cam in cams:
        gi, _, center, *_ = cam
        ids = np.asarray(
            tree.query_ball_point(center, opts["max_distance_m"]), np.int64
        )
        if not len(ids):
            continue
        uv, good = project(pts[ids], cam)
        ids, uv = ids[good], uv[good]
        if not len(ids):
            continue
        vec = center - pts[ids]
        unit = vec / np.linalg.norm(vec, axis=1, keepdims=True)
        pix = np.floor(uv / opts["reduction"]).astype(int)
        r = opts["patch_r_px"]
        ok = (
            (abs((normals[ids] * unit).sum(axis=1)) >= opts["min_incidence"])
            & (pix >= r).all(1)
            & (pix < cam[-1] // opts["reduction"] - r).all(1)
        )
        if not ok.any():
            continue
        ids, vec, pix, unit = ids[ok], vec[ok], pix[ok], unit[ok]
        ray = np.ascontiguousarray(np.column_stack([pts[ids], vec]), np.float32)
        seen = ~rt.test_occlusions(ray, tnear=1.0e-4, tfar=0.99999, nthreads=3).numpy()
        if not seen.any():
            continue
        ids, pix, unit = ids[seen], pix[seen], unit[seen]
        img = bound_image(root, seg, receipts, cam, opts["reduction"])
        rgb = sample(img, pix, r)
        pos = (
            (canopy.green(rgb) >= opts["green_min"])
            & (rgb[:, 1] > rgb[:, 0])
            & (rgb[:, 1] > rgb[:, 2])
        )
        angle = np.degrees(np.arctan2(unit[:, 1], unit[:, 0])) % 360
        sid = np.floor(angle / step).astype(int)
        sid[unit[:, 2] > 0.92] = sectors.shape[1] - 1
        count[ids] += 1
        vote[ids[pos]] += 1
        sectors[ids[pos], sid[pos]] = True
        for col, test in enumerate((pos, ~pos)):
            first[ids[test & (first[ids, col] < 0)], col] = gi
        inspected.append(gi)
        if len(inspected) % 100 == 0:
            print(
                "inspected",
                len(inspected),
                "frames",
                int(count.sum()),
                "sightlines",
                flush=True,
            )
    nsec = sectors.sum(axis=1)
    return dict(
        views=count,
        positive=vote,
        sectors=nsec,
        examples=first,
        supported=supported(count, vote, nsec, opts),
    ), inspected


def refine(bundle, proposal, indices, evidence):
    if not np.array_equal(indices, np.flatnonzero(proposal["inferred"])):
        raise ValueError("candidate membership changed")
    keep = proposal["inferred"].copy()
    keep[indices] = evidence["supported"]
    actual = proposal["woody_faces"] & (~proposal["inferred"] | keep)
    label, ev = canopy.derive(bundle.data, keep)
    return dict(woody_faces=actual, inferred=keep, label_id=label, evidence_type=ev)


def run(manifest, folder, table, survey, crown, options, out):
    from common import load_config

    project = load_config()["project"]
    root = Path(project["photo_root"])
    pose_file = Path(project["stage1_sem"]) / "gate3/poses_local.json"
    b = read(manifest, folder)
    a = canopy.load(crown, survey, b)
    ids = np.flatnonzero(a["inferred"])
    opts = json.loads(options.read_text())
    frame_table(table, b.folder)
    with table.open() as fp:
        cams = list(cameras(csv.DictReader(fp), json.loads(pose_file.read_text())["A"]))
    tri = b.v[b.f[ids]].astype(float)
    cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals = cr / np.linalg.norm(cr, axis=1, keepdims=True)
    data, views = inspect(
        scene(b.v, b.f),
        tri.mean(axis=1),
        normals,
        cams,
        root,
        folder / "verified_seg",
        opts,
    )
    arrays = refine(b, a, ids, data)
    out.mkdir(exist_ok=False, parents=True)
    path = out / "appearance.npz"
    np.savez_compressed(path, faces=ids, **data, **arrays)
    info = dict(
        code=digest(Path(__file__)),
        options=opts,
        sha256=digest(path),
        input=b.binding,
        frame_table=digest(table),
        poses=digest(pose_file),
        crown=digest(crown / "canopy.json"),
        frames=views,
        candidates=len(ids),
        supported=int(arrays["inferred"].sum()),
        insufficient=int((data["views"] < opts["min_views"]).sum()),
        contextual=int((a["contextual"] & arrays["inferred"]).sum()),
    )
    (out / "appearance.json").write_text(
        json.dumps(info, indent=2, allow_nan=False) + "\n"
    )
    print(
        len(views),
        "frames",
        len(ids),
        "candidates",
        info["supported"],
        "supported",
        info["contextual"],
        "contextual",
    )


def load(directory, crown, survey, bundle):
    data = json.loads((directory / "appearance.json").read_text())
    p = directory / "appearance.npz"
    if (
        digest(p) != data["sha256"]
        or data["input"] != bundle.binding
        or data["crown"] != digest(crown / "canopy.json")
        or any(i % 5 == 0 for i in data["frames"])
    ):
        raise ValueError("changed appearance result")
    a = canopy.load(crown, survey, bundle)
    with np.load(p) as z:
        passed = supported(z["views"], z["positive"], z["sectors"], data["options"])
        for k, v in refine(bundle, a, z["faces"], {"supported": passed}).items():
            if not np.array_equal(v, z[k]):
                raise ValueError("inconsistent appearance evidence")
            a[k] = v
    # Validation can only shrink the original visible crown. Avoid reusing a rejected footprint.
    with np.load(survey / "survey.npz") as raw:
        hit = raw["face"]
    a["crown"] = a["crown"] & (hit >= 0) & a["woody_faces"][hit.clip(min=0)]
    a["contextual"] = a["contextual"] & a["inferred"]
    a["candidate_footprint"] = a.pop("footprint")
    return a


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["manifest", "folder", "table", "survey", "crown", "options", "out"]:
        parser.add_argument(name, type=Path)
    cv2.setNumThreads(2)
    run(**vars(parser.parse_args()))
