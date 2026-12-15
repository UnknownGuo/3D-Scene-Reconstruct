from pathlib import Path

import numpy as np
import pytest

from scratch.m3.qa import portable_scene as pc


def test_local_object_roundtrip_and_original_face_order(tmp_path):
    v = np.eye(4, 3, dtype="f4")
    f = np.array([[0, 2, 1], [0, 3, 1], [3, 2, 0]], "i4")
    ids = np.array([0, 2])
    lab = np.array([1, 0, 1])
    ev = np.array([1, 0, 2])
    palette = np.array([[0, 0, 0], [220, 60, 60]], "u1")
    exp = pc.object_mesh(tmp_path, "C01", v, f, ids, palette, lab, ev)
    assert exp["faces"] == 2 and exp["inferred"] == 1 and exp["observed"] == 1
    assert np.array_equal(np.load(tmp_path / "C01.npy"), ids)
    u, g, col = pc.read_ply(tmp_path / "C01.ply", 4, 2, True)
    assert np.array_equal(u[g], v[f[ids]])
    assert np.array_equal(col, palette[[1, 1]])
    with pytest.raises(ValueError, match="mixed"):
        pc.object_mesh(tmp_path, "C02", v, f, np.array([0, 1]), palette, lab, ev)
    with pytest.raises(ValueError, match="correspondence"):
        pc.compare_geometry(v, f, u, g[:, ::-1], ids)
    with pytest.raises(ValueError, match="length"):
        pc.read_ply(tmp_path / "C01.ply", 4, 2, False)


@pytest.mark.parametrize("ids", [[0, 0], [2, 1], [-1, 0], [1, 3], [0.0, 1.0]])
def test_object_rejects_bad_association(ids):
    v = np.eye(3)
    f = np.tile(np.arange(3), (3, 1))
    with pytest.raises(ValueError, match="index"):
        pc.compare_geometry(v, f, v, f[:2], np.array(ids))


def test_closed_baseline_plan():
    shared = dict(frame="local", binding={"mesh": "a"})
    expected = dict(
        **shared,
        source_to_local=[1],
        rf_layers=["soil"],
        faces=1,
        inputs={"rf2/scene.json": "h"},
    )
    row = dict(source="master", file="meshes/soil.ply", indices="meshes/soil.npy")
    case = dict(objects={"soil": {"layer": "soil"}}, faces=1, path="baseline.xml")
    s = dict(
        **shared,
        matrix=[1],
        owner_names=["soil"],
        scenarios={"baseline": case, "ground_fill": {}},
        registry={"soil": row, "proxy": {}},
    )
    cropped = pc.baseline_plan(expected, s)
    assert list(cropped["registry"]) == ["soil"]
    assert list(cropped["scenarios"]) == ["baseline"]
    row["source"] = "proxy"
    with pytest.raises(ValueError, match="proxy"):
        pc.baseline_plan(expected, s)
    row.update(source="master", file="../soil.ply")
    with pytest.raises(ValueError, match="asset"):
        pc.baseline_plan(expected, s)
    case["objects"]["extra"] = {}
    with pytest.raises(ValueError, match="RF base"):
        pc.baseline_plan(expected, s)


def test_require_source_and_fresh_destination(tmp_path):
    p = tmp_path / "input"
    p.write_bytes(b"orig")
    dest = Path(tmp_path, "nested", "output")
    with pytest.raises(ValueError, match="unbound"):
        pc.copy_bound(p, dest, "incorrect")
    assert not dest.exists()
    pc.copy_bound(p, dest, pc.digest(p))
    p.write_bytes(b"other")
    with pytest.raises(ValueError, match="unbound"):
        pc.copy_bound(p, dest, pc.digest(p))
    assert dest.read_bytes() == b"orig"
