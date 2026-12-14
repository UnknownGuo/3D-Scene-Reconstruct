#!/usr/bin/env python3
"""Run the T06 coverage freeze for one region in local model coordinates."""
import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from colmap_io import ColmapModel  # noqa: E402
from coverage import analyze  # noqa: E402


def kabsch(src, dst):
    x, y = src - src.mean(0), dst - dst.mean(0)
    if np.linalg.matrix_rank(x) < 2 or np.linalg.matrix_rank(y) < 2:
        raise ValueError("degenerate camera centre geometry")
    u, _, vt = np.linalg.svd(x.T @ y)
    correction = np.diag([1., 1., np.sign(np.linalg.det(vt.T @ u.T))])
    rotation = vt.T @ correction @ u.T
    return rotation, dst.mean(0) - rotation @ src.mean(0)


class LocalModel:
    """Wrap a COLMAP model with the model->local Kabsch transform."""

    def __init__(self, model, Rmap, tmap):
        self.model = model
        self.Rmap = Rmap
        self.tmap = tmap
        self.images = model.images
        self.cameras = model.cameras

    def camera_for_image(self, image):
        return self.model.camera_for_image(image)

    def pose(self, image):
        if isinstance(image, str):
            image = next(v for v in self.images.values() if v["name"] == image)
        Rm, tm, Cm = self.model.pose(image)
        R = Rm @ self.Rmap.T
        C = self.Rmap @ Cm + self.tmap
        return R, -R @ C, C


def fit_local(model, manifest):
    names = []
    M = []
    P = []
    by_name = {v["name"]: v for v in model.images.values()}
    for row in manifest.values():
        name = row["filename"]
        if name not in by_name:
            continue
        names.append(name)
        M.append(model.pose(by_name[name])[2])
        P.append([float(row["x"]), float(row["y"]), float(row["z"])])
    if len(M) < 3:
        raise ValueError("not enough matched cameras for local fit")
    return kabsch(np.asarray(M), np.asarray(P))



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--step", type=float, default=2.0)
    ap.add_argument("--ground-z", type=float, default=None)
    args = ap.parse_args()
    frames = [dict(r) for r in csv.DictReader(open(args.frames))]
    for r in frames:
        r["global_index"] = int(r["global_index"])
        r["image_id"] = int(r["image_id"])
    manifest = {int(r["global_index"]): r for r in csv.DictReader(open(args.manifest))}
    model = ColmapModel.load(args.model)
    selected = {}
    for fr in frames:
        gi = fr["global_index"]
        row = manifest[gi]
        im = model.images[fr["image_id"]]
        if (gi in selected or any(row[k] != fr[k] for k in ("flight", "filename", "split"))
                or im["name"] not in (fr["filename"], fr["relative_path"])
                or im["camera_id"] != int(fr["camera_id"])):
            raise ValueError(f"inconsistent camera identity for {gi}")
        selected[gi] = dict(row, filename=im["name"])
    manifest = selected
    Rmap, tmap = fit_local(model, manifest)
    lm = LocalModel(model, Rmap, tmap)
    by_name = {v["name"]: v for v in model.images.values()}
    M, P = [], []
    for row in manifest.values():
        if row["filename"] in by_name:
            M.append(model.pose(by_name[row["filename"]])[2])
            P.append([float(row["x"]), float(row["y"]), float(row["z"])])
    res = np.linalg.norm((Rmap @ np.asarray(M).T).T + tmap - np.asarray(P), axis=1)
    residuals = {"P50": round(float(np.percentile(res, 50)), 4),
                 "P90": round(float(np.percentile(res, 90)), 4),
                 "max": round(float(res.max()), 4),
                 "n": int(len(res))}
    if args.ground_z is None:
        pts = np.asarray([p["xyz"] for p in model.points3D.values()])
        pts = (Rmap @ pts.T).T + tmap
        ground_z = float(np.percentile(pts[:, 2], 1.0))
        basis = "sparse_points_p1"
        print("ground_z from sparse p1", round(ground_z, 3))
    else:
        ground_z = args.ground_z
        basis = "fixed_argument"
    summary = analyze(lm, frames, manifest, args.out, ground_z=ground_z, step=args.step,
                      ground_basis=basis, transform_residuals=residuals)
    print(summary)



if __name__ == "__main__":
    main()
