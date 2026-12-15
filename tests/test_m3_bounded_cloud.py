import numpy as np
import pytest

from scratch.m3.refine.cloud import POINT, header, merge, read_cloud, reduce_slab, valid


def samples(xs):
    v = np.zeros(len(xs), dtype=POINT)
    v["x"] = xs
    v["z"] = 1.5
    v["y"] = 0.25
    v["nz"] = 1
    v["red"] = np.arange(len(xs))
    return v


def test_nearest_real_samples_do_not_bridge():
    v = samples([0.1, 0.45, -0.97, -0.21, 1.05])
    selected = reduce_slab(v, 1)
    assert selected["red"].tolist() == [3, 1, 4]
    assert all(any(x.tobytes() == y.tobytes() for y in v) for x in selected)
    with pytest.raises(ValueError, match="positive"):
        reduce_slab(v, 0.0)


def test_only_train_envelope_is_used_in_local_metric_space():
    v = samples([-0.1, 0.1, 1.1, 2.1, 0.35])
    v["nz"][-1] = 0.3
    mat = np.eye(4)
    mat[:3, 3] = [1, 0, -2]
    grid = {"x0": 0.0, "y0": 0.0, "step": 1.0}
    mask = np.array([[False, True, False]])
    assert valid(v, mat, grid, mask, [-1, 0]).tolist() == [
        False,
        True,
        False,
        False,
        False,
    ]
    v["x"][1] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        valid(v, mat, grid, mask, [-1, 0])


def test_streaming_reduction_is_global_across_batches(tmp_path):
    src = [tmp_path / "a.ply", tmp_path / "b.ply"]
    for p, x in zip(src, [[0.1, 1.1, 3.5], [0.48, 1.9, 2.51]]):
        p.write_bytes(header(len(x)) + samples(x).tobytes())
    grid = {"x0": 0.0, "y0": 0.0, "step": 1}
    args = (np.eye(4), grid, np.ones((1, 3), bool), [-1, 2])
    out = tmp_path / "result.ply"
    report = merge(src, out, *args, voxel=1.0, chunk=1)
    assert report["retained"] == 3 and report["inputs"][0]["kept"] == 2
    assert np.allclose(sorted(read_cloud(out)["x"]), [0.48, 1.1, 2.51])
    with pytest.raises(FileExistsError):
        merge(src, out, *args, voxel=1.0)
    with pytest.raises(ValueError, match="repeated"):
        merge([src[0], src[0]], tmp_path / "repeat.ply", *args, voxel=1.0)
    with pytest.raises(ValueError, match="overlapping"):
        merge(src, tmp_path / "unmerged.ply", *args, voxel=0.0)


def test_no_voxel_keeps_source_samples_unchanged(tmp_path):
    a = samples([0.1, 0.2, 1.2, 3.2])
    path = tmp_path / "in.ply"
    path.write_bytes(header(len(a)) + a.tobytes())
    out = tmp_path / "out.ply"
    merge(
        [path],
        out,
        np.eye(4),
        dict(x0=0, y0=0, step=1),
        np.ones((2, 2), bool),
        [0, 2],
        0.0,
    )
    assert read_cloud(out).tobytes() == a[:3].tobytes()
