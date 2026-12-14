#!/usr/bin/env python3
"""R02/R13: mesh-frame metadata is mandatory; compact aggregation stays exact."""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "pipeline"))
sys.path.insert(0, str(REPO / "tests"))
import gate3_vote as v  # noqa: E402
import mesh_io  # noqa: E402
import vote_ops  # noqa: E402
from test_r06_mesh_ply import _write_binary_facecolor  # noqa: E402


def _manifest(tmp, entry):
    p = Path(tmp) / "m.json"
    p.write_text(json.dumps({"meshes": {"A": entry}}))
    return p


def test_frame_metadata_required():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "a.ply"
        _write_binary_facecolor(p)
        digest = mesh_io.mesh_digest(mesh_io.load_mesh(p))
        old = v.MESH_MANIFEST
        try:
            v.MESH_MANIFEST = str(_manifest(td, {"path": str(p), "digest": digest}))
            try:
                v.load_region("A")
            except ValueError as e:
                assert "coordinate_frame" in str(e), e
            else:
                raise AssertionError("mesh without coordinate frame accepted")
            v.MESH_MANIFEST = str(_manifest(td, {"path": str(p), "digest": ""}))
            try:
                v.load_region("A")
            except ValueError as e:
                assert "digest" in str(e), e
            else:
                raise AssertionError("empty digest accepted")
            print("PASS frame_metadata_required")
        finally:
            v.MESH_MANIFEST = old


def test_transform_applied():
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
    M = np.eye(4)
    M[0, 3] = 10.0
    out, mat = v._apply_transform(V, {"type": "matrix4", "matrix": M.tolist()})
    assert np.allclose(out[:, 0], [10, 11, 10]), out
    assert mat.shape == (4, 4)
    same, _ = v._apply_transform(V, {"type": "identity"})
    assert np.array_equal(same, V)
    print("PASS transform_applied")


def test_compact_aggregation_matches_full():
    rng = np.random.default_rng(7)
    nf, ncls = 50, 7
    fids = rng.integers(0, nf, 500)
    labs = rng.integers(0, ncls + 1, 500)
    w = rng.random(500)
    add_full, pix_full, cls_full = vote_ops.aggregate_frame(fids, labs, w, nf, ncls)
    uniq, add, pix = vote_ops.aggregate_frame_compact(fids, labs, w, nf, ncls)
    assert add.shape[0] == len(np.unique(fids)), add.shape
    assert np.allclose(add_full[uniq], add, atol=1e-12)
    assert np.array_equal(pix_full[uniq], pix)
    # A frame that hits 3 of 1,000,000 faces must not allocate a full matrix.
    u2, a2, p2 = vote_ops.aggregate_frame_compact(
        np.array([1, 2, 3]), np.array([1, 2, 3]), np.ones(3), 1_000_000, 7)
    assert a2.shape == (3, 8), a2.shape
    print("PASS compact_aggregation", a2.shape)


def test_ground_grid_ignores_roof_and_fills_gaps():
    pts = np.array([[x, y, 0.0] for x in range(-20, 21, 2) for y in range(-20, 21, 2)], float)
    pts = np.vstack([pts, [[0, 0, 20.0]]])
    g = vote_ops.GroundGrid(pts, cell=2.0, radius=8.0, percentile=5.0)
    z, kind = g.query((0.0, 0.0))
    assert abs(z) < 1e-6, (z, kind)
    z2, kind2 = g.query((200.0, 200.0))
    assert z2 is None and kind2 == "out_of_grid"
    print("PASS ground_grid", z, kind)


def test_pose_mesh_registration_blocked():
    import l0_scene
    root = Path(tempfile.mkdtemp(prefix="r02_shift_"))
    root, manifest, table, face_label, V, F, poses = l0_scene.write_scene(root)
    p = json.loads((root / "gate" / "gate3" / "poses_local.json").read_text())
    for e in p["miniA"]["frames"].values():
        e["C"] = [e["C"][0] + 50.0, e["C"][1], e["C"][2]]
    (root / "gate" / "gate3" / "poses_local.json").write_text(json.dumps(p))
    proc = l0_scene.run_vote(root, manifest)
    out = proc.stdout + proc.stderr
    assert proc.returncode != 0, out
    assert "pose-mesh registration mismatch" in out, out[-1200:]
    print("PASS registration_blocked")


if __name__ == "__main__":
    test_frame_metadata_required()
    test_transform_applied()
    test_compact_aggregation_matches_full()
    test_ground_grid_ignores_roof_and_fills_gaps()
    test_pose_mesh_registration_blocked()
    print("ALL_PASS")
