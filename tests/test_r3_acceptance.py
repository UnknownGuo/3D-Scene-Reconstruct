from pathlib import Path
import sys
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ("pipeline", "tests", "scratch/r2")]
import colmap_io
import t14_inventory
from test_r03_r04_gates import _scene, _expect_fail
import l0_scene


def test_normal_planes(tmp_path):
    p = tmp_path / "normal.bin"
    a = np.eye(3, dtype="<f4")[[0, 2, 1, 1]].reshape(2, 2, 3)
    p.write_bytes(b"2&2&3&" + a.transpose(2, 0, 1).tobytes())
    assert np.array_equal(t14_inventory.read_array(p)[0], a)


@pytest.mark.parametrize("name,params", [
    ("PINHOLE", (1000, 1000, 320, 240)),
    ("SIMPLE_PINHOLE", (1000, 320, 240)),
    ("FOV", (1000, 1000, 320, 240, 0)),
])
def test_no_distortion(name, params):
    camera = dict(model=name, params=params)
    for fn in (colmap_io.distort_normalized, colmap_io.undistort_normalized):
        assert np.allclose(fn(camera, .1, .2), [.1, .2])


@pytest.mark.parametrize("case,why", [
    ("zero", "no positive-weight"),
    ("digest", "missing vocab_sha256"),
    ("shape", "invalid label/confidence shape"),
    ("checkpoint", "checkpoint residual"),
    ("units", "units"),
    ("one", None),
])
def test_production_guards(case, why):
    root, manifest, *_ = _scene()
    entry = manifest["meshes"]["miniA"]
    if case == "checkpoint":
        entry["checkpoints"][0]["model"][0] += 1000
    if case == "units":
        entry["units"] = "mm"
    for i, p in enumerate(sorted((root / "seg/miniA").glob("*.npz"))):
        z = dict(np.load(p))
        if case == "zero" or (case == "one" and i > 0):
            z["conf_map"].fill(0)
        if case == "digest":
            del z["vocab_sha256"]
        if case == "shape":
            z["conf_map"] = z["conf_map"].reshape(1, -1)
        np.savez_compressed(p, **z)
    if why:
        _expect_fail(root, manifest, why)
    else:
        proc = l0_scene.run_vote(root, manifest)
        assert proc.returncode == 0, proc.stderr
        z = np.load(root / "out/miniA_04_mesh_attributes.npz")
        assert z["valid_view_count"].max() == 1
        assert z["class_view_count"].max() == 1
        assert not (z["evidence_type"] == 1).any()
