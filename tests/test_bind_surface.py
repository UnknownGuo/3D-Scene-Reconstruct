from pathlib import Path
import json
import numpy as np
import pytest

from scratch.m3.refine.bind_surface import (
    digest,
    invalid_faces,
    read_raw,
    run,
    select,
    write_mesh,
)


def example():
    v = np.array(
        [
            [0.0, 0.0, 0.0],
            [1e-6, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [3.0, 2.0, 3.0],
            [1.0, 0.0, 0.0],
        ]
    )
    f = np.array([[0, 1, 2], [0, 3, 2], [2, 2, 4], [2, 3, 5]])
    m = np.eye(4)
    m[0, -1] = 300
    return v, f, m


def test_raw_and_registered_exclusions_have_different_reasons():
    v, f, m = example()
    a = select(v, f, (v + m[:3, -1]).astype("f"))
    assert a["raw_bad"].tolist() == [2]
    assert a["precision_bad"].tolist() == [0]
    assert a["vertex"].tolist() == [0, 2, 3, 5]
    assert a["face"].tolist() == [1, 3]
    assert np.array_equal(a["vertex"][a["triangles"]], f[[1, 3]])
    with pytest.raises(ValueError, match="precision"):
        select(v, f, v)
    with pytest.raises(ValueError, match="no valid"):
        select(v, f[:1], (v + m[:3, -1]).astype("f"))


def test_nonfinite_bad_faces_and_invalid_index():
    v, f, _ = example()
    v[1, 2] = np.nan
    assert invalid_faces(v, f, chunk=1).tolist() == [True, False, True, False]
    with pytest.raises(ValueError, match="array"):
        invalid_faces(v, f - 1)
    with pytest.raises(ValueError, match="array"):
        invalid_faces(v, f.astype(float))


def test_bind_colours_and_integrity(tmp_path):
    import mesh_io

    assert (
        Path(mesh_io.__file__).resolve()
        == Path(__file__).resolve().parents[1] / "pipeline/mesh_io.py"
    )
    v, f, m = example()
    vc = np.arange(18, dtype=np.uint8).reshape(6, 3)
    fc = np.arange(12, dtype=np.uint8).reshape(4, 3)
    raw = tmp_path / "original.ply"
    write_mesh(raw, v, f, vc, fc)
    cloud = tmp_path / "surface.ply"
    cloud.write_bytes(b"input")
    header = (
        f"comment --depth 10\ncomment --in {cloud}\n"
        f"comment --out {raw}\ncomment \t--trim 7.000000\nend_header\n"
    )
    raw.write_bytes(raw.read_bytes().replace(b"end_header\n", header.encode()))
    ref = tmp_path / "reference.json"
    entry = dict(
        coordinate_frame="colmap_model",
        units="m",
        up_axis="z",
        transform={"type": "matrix4", "matrix": m.tolist()},
        transform_fit={"n": 50},
        target_frame="metric",
    )
    ref.write_text(json.dumps({"meshes": {"A": entry}}))
    inp = tmp_path / "surface.json"
    inp.write_text(
        json.dumps({"matrix": m.tolist(), "sha256": digest(cloud), "voxel_m": 0.0})
    )
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="header"):
        run(raw, ref, inp, out, "A", 10, 9)
    run(raw, ref, inp, out, "A", 10, 7)
    manifest = json.loads((out / "mesh_manifest.json").read_text())["meshes"]["A"]
    path = Path(manifest["path"])
    ids = np.load(out / "original_indices.npz")
    vv, ff, col, face = read_raw(path)
    assert digest(path) == manifest["file_sha256"]
    assert manifest["digest"] == mesh_io.mesh_digest(mesh_io.load_mesh(path))
    assert np.array_equal(vv, v[ids["vertex"]])
    assert np.array_equal(f[ids["face"]], ids["vertex"][ff])
    assert np.array_equal(vc[ids["vertex"]], col) and np.array_equal(
        fc[ids["face"]], face
    )
    assert manifest["provenance"]["mapping_sha256"] == digest(
        out / "original_indices.npz"
    )
    cloud.write_bytes(b"changed")
    with pytest.raises(ValueError, match="cloud"):
        run(raw, ref, inp, out, "A", 10, 7)
