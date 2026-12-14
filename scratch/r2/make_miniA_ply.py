#!/usr/bin/env python3
"""Build the L0-C input: miniA Terra OBJ -> triangular PLY + mesh manifest.

Read-only with respect to the source; writes only under the given run dir.
"""
import json
import os
import struct
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "pipeline"))
from gate3_vote import lean_obj  # noqa: E402
import mesh_io  # noqa: E402

SRC = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem/pilot_miniA_3d/terra/MINIA/MINIA.obj"
OUT = os.environ.get("L0C_OUT", os.path.join(REPO, "runs", "20261214_r2", "l0c_input"))


def main():
    os.makedirs(OUT, exist_ok=True)
    V, F = lean_obj(SRC)
    v0, v1, v2 = V[F[:, 0]].astype(np.float64), V[F[:, 1]].astype(np.float64), V[F[:, 2]].astype(np.float64)
    area = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    keep = area > 1e-12
    removed = int((~keep).sum())
    F = F[keep]
    ply = os.path.join(OUT, "miniA_mesh.ply")
    with open(ply, "wb") as f:
        f.write(b"ply\nformat binary_little_endian 1.0\n")
        f.write(f"element vertex {len(V)}\n".encode())
        f.write(b"property float x\nproperty float y\nproperty float z\n")
        f.write(f"element face {len(F)}\n".encode())
        f.write(b"property list uchar int vertex_indices\nend_header\n")
        f.write(np.asarray(V, np.float32).tobytes())
        for a, b, c in F:
            f.write(struct.pack("<B3i", 3, int(a), int(b), int(c)))
    mesh = mesh_io.load_mesh(ply)
    digits = mesh_io.mesh_digest(mesh)
    manifest = {"meshes": {"A": {
        "path": ply,
        "digest": digits,
        "coordinate_frame": "terra_local_metric",
        "units": "m",
        "up_axis": "z",
        "transform": {"type": "identity"},
        "provenance": {
            "source": SRC,
            "degenerate_faces_removed": removed,
            "note": "miniA crop used by the previous L1 vote; identity transform "
                    "because poses_local and this Terra crop share the local frame",
            "independent_check": False,
        },
    }}}
    mp = os.path.join(OUT, "mesh_manifest.json")
    with open(mp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(json.dumps({"ply": ply, "vertices": len(V), "faces": len(F),
                      "degenerate_removed": removed,
                      "digest": digits, "manifest": mp}, indent=1))


if __name__ == "__main__":
    main()
