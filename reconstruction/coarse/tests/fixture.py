"""Tiny independent scene fixtures. No A photos, hand-labelled objects or survey files are read."""

import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np
import pycolmap as pc
from plyfile import PlyData, PlyElement

from common import Grid, Scene, save, sha


def mock(root, rich=True):
    # A rectangular scene with an L-shaped boundary and an internal source hole.
    # First roof and the car straddle tile boundaries, and the optional second fixture is flat.
    name = "Delta" if rich else "Plain"
    lib = Scene().lib
    names = [
        "unknown",
        "building",
        "hard_ground",
        "woody_vegetation",
        "grass",
        "bare_soil",
        "water",
        "vehicle",
    ]
    values = dict(
        id=name,
        root=".",
        library=str(lib),
        dense="dense",
        csv="training.csv",
        split="frames.csv",
        cameras="registration",
        coverage="region",
        cloud="points.ply",
        class_names=names,
        tile_m=12 if rich else 9,
    )
    cfg = root / "config.json"
    save(cfg, values)
    grid = dict(
        x0=-32.25 if rich else 208.23,
        y0=7.25 if rich else -140.7,
        nx=139 if rich else 97,
        ny=119 if rich else 73,
        step=0.5 if rich else 0.75,
    )
    g = Grid(grid)
    j, i = np.indices(g.shape)
    geometry = (j > 3) & (i > 1) & ((i > 21) | (j < 44))
    core = (i > 50) & (j < 64) & geometry if rich else np.zeros(g.shape, bool)
    hole = (i > 82) & (i < 91) & (j > 28) & (j < 35)
    valid = geometry & ~hole
    x, y = g.xy(j, i).transpose(2, 0, 1)
    z = np.full(g.shape, 1.5, "f4")
    cats = np.full(g.shape, 2, "u1")
    ids = np.zeros(g.shape, "i")
    surface = z.copy()
    if rich:
        for k, (cx, cy, height) in enumerate([(-18, 18, 8), (0, 18, 19), (16, 18, 14.8), (0, 50, 35)]):
            m = (abs(x - cx) < 5.7) & (abs(y - cy) < 4.2)
            if k == 0:
                m &= ~((x > cx) & (y > cy))
            cats[m] = 1
            surface[m] += height
            ids[m] = k + 1
        car = (abs(x) < 2.4) & (abs(y - 32) < 1.05)
        surface[car] += 1.46
        cats[car] = 7
        for cx, cy in [(-18, 32), (15, 45)]:
            ds = (x - cx) ** 2 + (y - cy) ** 2
            m = ds < 10
            cats[m] = 3
            surface[m] += 3.6 + 0.87 * np.sqrt(10 - ds[m])
        cats[(x >= 20) & (y > 40)] = 4
    dirs = [
        "region",
        "dense/sparse",
        "registration",
        "bound",
        "terrain",
        "product",
        "semantic/verified_seg/" + name,
    ]
    for folder in dirs:
        (root / folder).mkdir(exist_ok=True, parents=True)
    color = [
        [0, 0, 0],
        [220, 60, 60],
        [120, 120, 125],
        [40, 140, 60],
        [110, 200, 110],
        [150, 120, 80],
        [60, 110, 200],
        [250, 210, 60],
    ]
    tr = np.eye(4)
    tr[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    tr[:3, 3] = [3.4, 7.0, -4]

    def source(v):
        return (v - tr[:3, 3]) @ tr[:3, :3]

    def vert(v):
        a = np.empty(len(v), dtype=[(k, "f4") for k in "xyz"])
        for k, q in enumerate("xyz"):
            a[q] = v[:, k]
        return PlyElement.describe(a, "vertex")

    pts = np.stack([x, y, surface], -1)[valid]
    n = len(pts)
    vs = pts[:, None, :] + np.array([[[-0.28, -0.28, 0], [0.28, -0.28, 0], [0, 0.28, 0]]])
    f = np.empty(n, dtype=[("vertex_indices", "i4", (3,))])
    f["vertex_indices"] = np.arange(n * 3).reshape(-1, 3)
    p = root / "bound/surface.ply"
    PlyData([vert(source(vs.reshape(-1, 3))), PlyElement.describe(f, "face")], text=False).write(str(p))
    save(root / "bound/mesh_manifest.json", dict(meshes={name: dict(file_sha256=sha(p))}))
    # Point elevations and colours are known independently of the coarse model.
    p0 = np.repeat(pts, 6, 0)
    cls = np.repeat(cats[valid], 6)
    rng = np.random.default_rng(25)
    p0[:, :2] += rng.uniform(-0.18, 0.18, size=p0[:, :2].shape)
    canopy = cls == 3
    p0[canopy, 2] -= rng.uniform(0.0, 1.9, size=canopy.sum())
    data = np.empty(
        len(p0),
        dtype=[(k, "f") for k in ("x", "y", "z", "nz")] + [(k, "u1") for k in ["red", "green", "blue"]],
    )
    for h, c in enumerate("xyz"):
        data[c] = source(p0)[:, h]
    data["nz"] = 1
    for h, c in enumerate(["red", "green", "blue"]):
        data[c] = np.array(color)[cls, h]
    p0file = root / "points.ply"
    PlyData([PlyElement.describe(data, "vertex")], text=False).write(str(p0file))
    save(root / "points.json", dict(sha256=sha(p0file), matrix=tr, retained=len(data)))
    q = root / "region/coverage_masks.npz"
    np.savez(q, geometry=geometry, core=core)
    frames = 5
    save(
        root / "region/coverage_summary.json",
        dict(
            grid=grid,
            E_geometry_area_m2=geometry.sum() * g.s**2,
            E_geometry_core_area_m2=core.sum() * g.s**2,
            E_geometry_frames=frames + 2,
            train_frames=frames,
        ),
    )
    seg = root / "semantic/verified_seg"
    receipts = {}
    rec = pc.Reconstruction()
    camera = pc.Camera(
        model="PINHOLE", camera_id=1, width=800, height=640, params=[820.0, 820.0, 400.0, 320.0]
    )
    rec.add_camera_with_trivial_rig(camera)
    rows = ["filename,relative_path,image_id,global_index,split"]
    for k in range(1, frames + 1):
        xx, yy = (k - 3) * 0.8, 32 + (k % 2) * 1.8
        zcam = 36.0
        local = np.array([xx, yy, zcam])
        rot = np.diag([1.0, -1.0, -1.0]) @ tr[:3, :3]
        t = pc.Rigid3d(pc.Rotation3d(rot), -rot @ source(local))
        nm = f"q{k}.jpg"
        rec.add_image_with_trivial_frame(pc.Image(name=nm, image_id=k, camera_id=1), t)
        mask = np.full((640, 800), 2, "u1")
        if rich:
            rect = np.array([[-2.3, -0.94], [2.3, 0.94]]) + [0.0, 32.0]
            u = (rect - [xx, yy]) * [1, -1] * 820.0 / (zcam - 2.32) + [400, 320]
            cv2.rectangle(mask, tuple(np.int32(u.min(0))), tuple(np.int32(u.max(0))), 7, -1)
        key = f"seg_{k}"
        vocab = hashlib.sha256(repr(names[1:]).encode()).hexdigest()
        npz = seg / name / (key + ".npz")
        np.savez(
            npz,
            label_map=mask,
            conf_map=np.ones(mask.shape, "f4"),
            vocab_sha256=vocab,
            classes=names[1:],
        )
        done = seg / name / (key + ".done.json")
        save(done, dict(npz_sha256=sha(npz), image=nm, global_index=k, vocab_sha256=vocab))
        receipts[key] = sha(done)
        rows.append(f"{nm},{nm},{k},{k},train")
    for folder in [root / "registration", root / "dense/sparse"]:
        rec.write(str(folder))
    (root / "training.csv").write_text("\n".join(rows) + "\n")
    (root / "frames.csv").write_text(
        "\n".join(rows) + "\nhold.jpg,hold.jpg,21,21,val\nseal.jpg,seal.jpg,22,22,test\n"
    )
    save(
        root / "dense/train_workspace.json",
        dict(donor_pool="train only", input_csv=sha(root / "training.csv")),
    )
    save(seg / "index.json", dict(receipts=receipts))
    fid = np.full(g.shape, -1, "i4")
    fid[valid] = np.arange(n)
    survey = root / "terrain/survey.npz"
    np.savez(
        survey,
        top=surface,
        face=fid,
        up=np.ones(g.shape, "f4"),
        terrain=z,
        observed_ground=valid & (cats == 2),
    )
    save(
        root / "terrain/survey.json",
        dict(
            grid=grid,
            coverage=sha(q),
            sha256=sha(survey),
            binding=dict(mesh=sha(p), frame_index=sha(seg / "index.json")),
        ),
    )
    faces = root / "product/faces.npz"
    np.savez(faces, label_id=cats[valid], evidence_type=np.zeros(n, "u1"))
    save(
        root / "product/manifest.json",
        dict(
            coverage=sha(q),
            frame="synthetic",
            source_to_local=tr,
            classes=names,
            palette=color,
            unit="m",
            up="z",
            faces=n,
            outputs={"faces.npz": sha(faces)},
        ),
    )
    return cfg


if __name__ == "__main__":
    print(mock(Path(sys.argv[1]), "--plain" not in sys.argv))
