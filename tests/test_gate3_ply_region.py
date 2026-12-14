#!/usr/bin/env python3
"""T09 regression: gate3_vote loads a triangular PLY manifest, not Terra OBJ."""
import json
import os
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "pipeline"))
sys.path.insert(0, str(REPO / "tests"))
import gate3_vote as v  # noqa: E402
import mesh_io  # noqa: E402
from test_mesh_io import _write_ply, VERTS, FACES  # noqa: E402


def test_load_region_ply_and_digest():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "A.ply"
        _write_ply(p)
        mesh = mesh_io.load_mesh(p)
        manifest = {"meshes": {"A": {
            "path": str(p), "digest": mesh_io.mesh_digest(mesh),
            "coordinate_frame": "test-local-metric", "units": "m", "up_axis": "z",
            "transform": {"type": "identity"}}}}
        mp = Path(td) / "manifest.json"
        mp.write_text(json.dumps(manifest), encoding="utf-8")
        old = v.MESH_MANIFEST
        v.MESH_MANIFEST = str(mp)
        try:
            blocks, V, F, adj, info = v.load_region("A")
            assert blocks == [str(p)]
            assert V.shape == (8, 3) and F.shape == (4, 3)
            assert adj.shape == (2, 2)
            print("PASS load_region_ply", blocks, V.shape, F.shape)
            manifest["meshes"]["A"]["digest"] = "0" * 64
            mp.write_text(json.dumps(manifest), encoding="utf-8")
            try:
                v.load_region("A")
            except ValueError as e:
                assert "digest mismatch" in str(e)
                print("PASS digest_mismatch")
            else:
                raise AssertionError("digest mismatch accepted")
        finally:
            v.MESH_MANIFEST = old


if __name__ == "__main__":
    test_load_region_ply_and_digest()
    print("ALL_PASS")
