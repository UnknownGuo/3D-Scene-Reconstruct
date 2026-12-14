"""Independent check for the frozen R3 five-frame macro7 sample only."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d


def check(run, poses_path):
    frozen = Path(__file__).resolve().parents[2] / "reports/audit_20261214_r2/frozen"
    poses = json.loads(poses_path.read_text())["A"]
    fx, fy, cx, cy, *dist = poses["K"]
    camera = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]], dtype=float)
    manifest = json.loads((run / "l0c_input/l0c_mesh_manifest.json").read_text())
    entry = manifest["meshes"]["A"]
    mesh = o3d.io.read_triangle_mesh(entry["path"])
    mesh.transform(np.array(entry["transform"]["matrix"]))
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    attr = np.load(run / "l0c_target_vote/A_04_mesh_attributes.npz")
    faces = np.asarray(mesh.triangles, dtype=np.int32)
    if hashlib.sha1(faces.tobytes()).hexdigest() != attr["face_order_sha1"].item():
        raise ValueError("mesh order mismatch")
    counts = np.zeros(len(faces), dtype=int)
    with (frozen / "l0c_target50_frames.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if len({r["global_index"] for r in rows}) != 5 or len(rows) != 5:
        raise ValueError("expected five distinct frames")
    for row in rows:
        gi = int(row["global_index"])
        pose = poses["frames"][row["filename"]]
        if int(pose["global_index"]) != gi or row["split"] != "train":
            raise ValueError("unexpected frame")
        center = np.array(pose["C"])
        with np.load(run / f"l0c_target_seg/A/seg_{gi}.npz") as seg:
            labels = seg["label_map"]
            conf = seg["conf_map"].ravel()
        h, w = labels.shape
        grid = np.indices((h, w))[::-1].reshape(2, -1).T
        uv = (grid + 0.5) * (np.array(poses["wh"]) / [w, h])
        xy = cv2.undistortPoints(uv.reshape(-1, 1, 2), camera, np.array(dist)).reshape(-1, 2)
        dirs = np.c_[xy, np.ones(len(xy))] @ np.array(pose["R_wc"])
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        rays = np.column_stack([np.broadcast_to(center, dirs.shape), dirs])
        hit = scene.cast_rays(o3d.core.Tensor(rays.astype(np.float32)))
        ids = hit["primitive_ids"].numpy()
        nz = np.abs(hit["primitive_normals"].numpy()[:, 2])
        tags = labels.ravel()
        valid = np.isfinite(hit["t_hit"].numpy()) & (tags > 0) & (conf > 0)
        valid &= ~np.isin(tags, [2, 4, 5, 6]) | (nz > 0.5)
        counts[np.unique(ids[valid])] += 1
    np.testing.assert_array_equal(counts, attr["valid_view_count"])
    print("matched valid_view_count", len(counts))


if __name__ == "__main__":
    check(Path(sys.argv[1]), Path(sys.argv[2]))
