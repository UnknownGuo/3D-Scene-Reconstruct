"""mesh_manifest.py: strict manifest builder for freshly fused region meshes."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
import building_instances as bi  # noqa: E402
import mesh_io  # noqa: E402

SCRIPT = ROOT / "scratch" / "m3" / "mesh_manifest.py"


def _reference(tmp_path):
    ref = {"meshes": {"A": {
        "path": "/x/ref.ply", "digest": "0" * 64, "coordinate_frame": "colmap_model",
        "units": "m", "up_axis": "z",
        "transform": {"type": "matrix4", "matrix": [[1, 0, 0, 5.0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]},
        "target_frame": "terra_local_metric", "transform_fit": {"note": "test"}}}}
    p = tmp_path / "ref_manifest.json"
    p.write_text(json.dumps(ref))
    return p


def _run(mesh, out, ref, tmp_path):
    return subprocess.run([sys.executable, str(SCRIPT), "--mesh", str(mesh), "--out", str(out),
                           "--reference", str(ref), "--region", "TEST", "--fusion", "unit",
                           "--poisson", "unit"], cwd=str(ROOT), capture_output=True, text=True)


def test_valid_mesh_manifest_copies_transform_and_binds_digest(tmp_path):
    V = np.array([[0, 0, 0], [4, 0, 0], [0, 4, 0], [0, 0, 3]], dtype=np.float32)
    F = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
    mesh = tmp_path / "m.ply"
    bi.write_ply(str(mesh), V, F)
    ref = _reference(tmp_path)
    out = tmp_path / "manifest.json"
    r = _run(mesh, out, ref, tmp_path)
    assert r.returncode == 0, r.stderr
    entry = json.loads(out.read_text())["meshes"]["A"]
    assert entry["units"] == "m" and entry["up_axis"] == "z"
    assert entry["coordinate_frame"] == "colmap_model"
    assert entry["transform"]["matrix"][0][3] == 5.0
    loaded = mesh_io.load_mesh(entry["path"])
    assert entry["digest"] == mesh_io.mesh_digest(loaded)
    assert entry["provenance"]["raw_load_mesh"] == "PASS"
    assert entry["provenance"]["repair"] is None


def test_degenerate_mesh_gets_explicit_candidate(tmp_path):
    V = np.array([[0, 0, 0], [4, 0, 0], [0, 4, 0], [0, 0, 3]], dtype=np.float32)
    # face (0,0,1) repeats a vertex -> degenerate; strict load_mesh must reject raw
    F = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3], [0, 0, 1]])
    mesh = tmp_path / "bad.ply"
    bi.write_ply(str(mesh), V, F)
    ref = _reference(tmp_path)
    out = tmp_path / "manifest.json"
    r = _run(mesh, out, ref, tmp_path)
    assert r.returncode == 0, r.stderr
    entry = json.loads(out.read_text())["meshes"]["A"]
    assert "candidate" in entry["path"]
    assert entry["provenance"]["raw_load_mesh"].startswith("FAIL")
    rep = entry["provenance"]["repair"]
    assert rep["faces_after"] < rep["faces_before"]
    loaded = mesh_io.load_mesh(entry["path"])
    assert entry["digest"] == mesh_io.mesh_digest(loaded)
