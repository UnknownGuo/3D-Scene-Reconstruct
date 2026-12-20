"""Recover vehicle observations from the full, frozen input split. No object list or crop overrides."""

import csv
from collections import Counter

import cv2
import numpy as np

from common import Scene, base, ensure, read, save, sha


def cameras(s):
    import pycolmap as pc

    reg = pc.Reconstruction(s.path("cameras"))
    train = pc.Reconstruction(s.path("dense") / "sparse")
    with s.path("csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    cc = {q.name: q for q in train.images.values()}
    ensure(len(cc) == len(train.images) == len(rows), "camera or frame count mismatch")
    ensure(set(cc) == set(r["filename"] for r in rows), "unbound train split")
    mat = np.asarray(s.evidence()["matrix"])
    out = {}
    for r in rows:
        name = r["filename"]
        g = int(r["global_index"])
        i = reg.images[int(r["image_id"])]
        cam = reg.cameras[i.camera_id]
        ensure(i.name == name and r["split"] == "train" and g not in out, "not a training image")
        R = i.cam_from_world().rotation.matrix()
        c = i.projection_center()
        ensure(
            np.linalg.norm(c - cc[name].projection_center()) < 0.0001
            and np.linalg.norm(R - cc[name].cam_from_world().rotation.matrix()) < 0.0001,
            "registration mismatch",
        )
        ensure(
            cam.model_name in ["OPENCV", "PINHOLE", "SIMPLE_RADIAL", "RADIAL", "SIMPLE_PINHOLE"],
            "unsupported camera type " + cam.model_name,
        )
        dist = np.zeros(5)
        if cam.model_name == "OPENCV":
            dist[:4] = cam.params[4:]
        elif cam.model_name in ["SIMPLE_RADIAL", "RADIAL"]:
            dist[: len(cam.params) - 3] = cam.params[3:]
        out[g] = dict(
            w=cam.width,
            h=cam.height,
            K=cam.calibration_matrix(),
            D=dist,
            R=R @ mat[:3, :3].T,
            C=mat[:3, :3] @ c + mat[:3, 3],
            file=r["relative_path"],
        )
    save(s.work / "train.json", out)
    return out


def rays(uv, cam):
    q = cv2.undistortPoints(
        np.array(uv, dtype=float).reshape(-1, 1, 2), np.asarray(cam["K"]), np.asarray(cam["D"])
    )[:, 0]
    return np.c_[q, np.ones(len(q))] @ np.asarray(cam["R"])


def project(xyz, cam):
    K = np.asarray(cam["K"])
    D = np.asarray(cam["D"])
    p = (xyz - np.asarray(cam["C"])) @ np.asarray(cam["R"]).T
    norm = p[:, :2] / np.maximum(p[:, 2:], 1e-6)
    lim = 1.28 * np.hypot(
        max(cam["w"] - K[0, 2], K[0, 2]) / K[0, 0], max(cam["h"] - K[1, 2], K[1, 2]) / K[1, 1]
    )
    valid = (p[:, 2] > 0) & (np.linalg.norm(norm, axis=1) <= lim)
    uv = np.full((len(p), 2), np.nan)
    if valid.any():
        uv[valid] = cv2.projectPoints(p[valid], np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2)
    return uv, valid


def extract(s):
    g, d = base(s)
    cams = cameras(s)
    seg = s.source / "semantic/verified_seg"
    index = read(seg / "index.json")
    receipt = index["receipts"]
    vocab = index.get("vocab_sha256")
    ensure(set(receipt) == {f"seg_{i}" for i in cams}, "unbound segmentation records")
    out = []
    n = 0
    counts = Counter()
    ref = d["observed"] & d["e"]
    prior = np.median(d["terrain"][ref if ref.any() else d["valid"]])
    cls = s.names.index("vehicle")
    for k, (i, cam) in enumerate(cams.items()):
        p = seg / s.id / f"seg_{i}"
        done = p.with_suffix(".done.json")
        npz = p.with_suffix(".npz")
        b = read(done)
        ensure(
            sha(done) == receipt[p.name]
            and sha(npz) == b["npz_sha256"]
            and b["image"] == cam["file"]
            and b["global_index"] == i,
            "mask not bound to train image",
        )
        if vocab is None:
            vocab = b["vocab_sha256"]
        ensure(
            b["vocab_sha256"] == vocab and b.get("status", "complete") == "complete",
            "inconsistent mask vocabulary or incomplete result",
        )
        if "config_sha256" in index:
            ensure(b["config_sha256"] == index["config_sha256"], "inconsistent mask config")
        q = np.load(npz)
        lbl = q["label_map"]
        conf = q["conf_map"]
        ensure(
            q["classes"].tolist() == s.names[1:] and q["vocab_sha256"].item() == b["vocab_sha256"],
            "class order",
        )
        ensure(
            lbl.ndim == 2
            and lbl.shape == conf.shape
            and lbl.size > 0
            and int(lbl.max()) < len(s.names)
            and int(lbl.min()) >= 0,
            "invalid mask classes",
        )
        q.close()
        mask = (lbl == cls).astype("uint8")
        C = cam["C"]
        for loop in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            if cv2.contourArea(loop) < 32:
                continue
            n += 1
            ij = loop[:, 0]
            if (ij < 1).any() or (ij >= np.array(mask.shape[::-1]) - 1).any():
                counts["edge"] += 1
                continue
            uv = (ij + 0.5) * np.array([cam["w"] / mask.shape[1], cam["h"] / mask.shape[0]])
            dirs = rays(uv, cam)
            if dirs[:, 2].max() > -0.23:
                counts["oblique"] += 1
                continue
            z = prior + 0.82
            for _ in range(3):
                xy = C[:2] + dirs[:, :2] * ((z - C[2]) / dirs[:, 2:])
                z = float(g.bilinear(d["terrain"], xy.mean(0))[0]) + 0.82
            (x, y), (a, b), ang = cv2.minAreaRect(np.float32(xy))
            if a < b:
                a, b, ang = b, a, ang + 90
            if not g.value(d["e"], [x, y], False):
                counts["outside"] += 1
                continue
            if not (2.2 < a < 15.5 and 0.92 < b < 5.1 and a > 1.18 * b):
                counts["shape"] += 1
                continue
            factor = cv2.contourArea(np.float32(xy)) / (a * b)
            if factor < 0.45:
                counts["fragment"] += 1
                continue
            rel = xy[:: max(1, len(xy) // 48)]
            out.append(
                dict(
                    frame=i,
                    xy=[x, y],
                    z=z - 0.82,
                    axis=ang % 180,
                    length=a,
                    width=b,
                    boxfill=factor,
                    conf=float(np.mean(conf[ij[:, 1], ij[:, 0]])),
                    tilt=float(-cam["R"][2, 2]),
                    p=np.round(rel, 4),
                )
            )
        if k % 240 == 0:
            print("read", k, "vehicles", len(out))
    print("observations", len(out), "raw", n, "views", len(cams), "reject", counts)
    save(s.work / "mask_observations.json", out)
    save(s.work / "views_checked.json", dict(views=len(cams), raw=n, valid=len(out), exclude=counts))


if __name__ == "__main__":
    extract(Scene())
