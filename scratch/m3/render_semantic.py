#!/usr/bin/env python3
"""Render semantic/evidence face-centroid clouds for any vote dir (env VOTE/OUT)."""
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "pipeline"))
import mesh_io  # noqa: E402

VOTE = os.environ["VOTE"]
OUT = os.environ["OUT"]
TAG = os.environ.get("TAG", "A")


def render_cloud(mesh, out_dir, name_tag):
    import open3d as o3d
    V = np.asarray(mesh["vertices"], np.float64)
    F = np.asarray(mesh["faces"], np.int64)
    cen = V[F].mean(axis=1)
    cols = np.asarray(mesh.get("face_colors", np.full((len(F), 3), 128, np.uint8)),
                      np.float64) / 255.0
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(cen)
    pcd.colors = o3d.utility.Vector3dVector(cols)
    c = cen.mean(axis=0)
    ext = cen.max(axis=0) - cen.min(axis=0)
    r = max(ext[0], ext[1])

    def one(eye, up, name, sz):
        rr = o3d.visualization.rendering.OffscreenRenderer(1920, 1440)
        rr.scene.set_background([1, 1, 1, 1])
        mat = o3d.visualization.rendering.MaterialRecord()
        mat.shader = "defaultUnlit"
        mat.point_size = sz
        rr.scene.add_geometry("p", pcd, mat)
        rr.setup_camera(50.0, c, np.asarray(eye, float), np.asarray(up, float))
        o3d.io.write_image(os.path.join(out_dir, name), rr.render_to_image())

    one([c[0], c[1], c[2] + r * 1.35], [0, 1, 0], f"{name_tag}_top.png", 3)
    one([c[0] + r * 0.9, c[1] - r * 0.9, c[2] + r * 0.7], [0, 0, 1],
        f"{name_tag}_oblique.png", 3)


def main():
    os.makedirs(OUT, exist_ok=True)
    for tag in (f"{TAG}_04_mesh_semantic", f"{TAG}_04_mesh_evidence"):
        p = os.path.join(VOTE, tag + ".ply")
        m = mesh_io.load_mesh(p, allow_degenerate=True)
        print(tag, len(m["faces"]), "faces",
              "colors" if "face_colors" in m else "NO-COLORS")
        render_cloud(m, OUT, tag)
    print("done")


if __name__ == "__main__":
    main()
