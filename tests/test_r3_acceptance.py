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
        if "vocab_sha256" in z:
            l0_scene.seal_frame(p)
    if why:
        _expect_fail(root, manifest, why)
    else:
        proc = l0_scene.run_vote(root, manifest)
        assert proc.returncode == 0, proc.stderr
        z = np.load(root / "out/miniA_04_mesh_attributes.npz")
        assert z["valid_view_count"].max() == 1
        assert z["class_view_count"].max() == 1
        assert not (z["evidence_type"] == 1).any()


def test_coverage_order_and_consumer(tmp_path, monkeypatch):
    import itertools
    import coverage
    import gate3_segment as segment
    import gate3_vote as vote
    from test_r11_coverage import FakeModel

    specs = [(str(i), 300-30*np.cos(t), -30*np.sin(t), 80, 0)
             for i, t in enumerate(np.deg2rad([0, -8, 8]))]
    model = FakeModel(specs)
    rows = [dict(global_index=i+1, image_id=i+1, filename=str(i), split="train",
                 region="A", flight="f", relative_path=f"f/{i}", camera_id=1)
            for i in range(3)]
    for order in itertools.permutations(rows):
        e, _, _ = coverage.direction_support(model, order, 299., -1., 2.,
                                             (1, 1), 0., "geometry")
        assert e[0, 0]
    manifest = {i+1: dict(x=s[1], y=s[2]) for i, s in enumerate(specs)}
    coverage.analyze(model, rows, manifest, str(tmp_path))
    selection = str(tmp_path / "selected_train.csv")
    monkeypatch.setenv("SEG_FRAMES", selection)
    assert segment.load_selected_frames("A")[0] == vote.read_frame_table(selection)


def test_no_nonmanifold_propagation():
    import gate3_vote as vote
    assert not vote.face_adjacency_lean(np.array([[0,1,2], [0,1,3], [0,1,4]])).size


def test_wrong_photo_blocked():
    root, manifest, *_ = _scene()
    a, b = sorted((root / "seg/miniA").glob("*.npz"))[:2]
    a.write_bytes(b.read_bytes())
    _expect_fail(root, manifest, "identity mismatch")


def test_replaced_photo_blocked():
    root, manifest, *_ = _scene()
    (root / "c0.jpg").write_bytes(b"xx")
    _expect_fail(root, manifest, "source_sha256")


def test_compact_pixel_oracle():
    import vote_ops
    rng = np.random.default_rng(123)
    faces = rng.integers(0, 31, 511)
    labels = rng.integers(1, 8, len(faces))
    weights = rng.random(len(faces))
    expected = np.zeros((33, 8))
    counts = np.zeros(33, dtype=int)
    for face, label, weight in zip(faces, labels, weights):
        expected[face, label] += weight
        counts[face] += 1
    idx, sums, pixels = vote_ops.aggregate_frame_compact(faces, labels, weights, 33, 7)
    np.testing.assert_array_equal(idx, np.flatnonzero(counts))
    np.testing.assert_array_equal(pixels, counts[idx])
    np.testing.assert_allclose(sums, expected[idx] / counts[idx, None])


def test_camera_nonuniform_resize():
    import gate3_vote as vote
    K = [10, 10, 4, 3]
    ray = vote.ray_dirs(K, [], 4, 2, (0.5, 1/3))[0, 0]
    np.testing.assert_allclose(ray, [-0.3, -0.15, 1])
    with pytest.raises(ValueError, match="unsupported"):
        vote.camera_of({"camera_model": "FOV"}, {"K": K, "wh": [8, 6]})


def test_inventory_missing_both(tmp_path):
    refs = tmp_path / "refs.txt"
    refs.write_text("nested/image.jpg\n")
    result = t14_inventory.inventory(str(tmp_path), str(tmp_path / "out"), references=refs)
    assert result["verdict"] == "FAIL"
    assert result["anomalies"][0]["image"] == "nested/image.jpg.geometric.bin"
