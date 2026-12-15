import numpy as np
import pytest

from scratch.m3.qa import fusion_overlap as ov


OPT = dict(min_support=3, max_local_range_m=0.5, delta_m=1.0)


def add(acc, k, points):
    g = dict(x0=-1, y0=0, nx=4, ny=2, step=1.0)
    count = np.zeros((2, 4), "i4")
    lo = np.full_like(count, np.inf, dtype=float)
    hi = -lo.copy()
    ov.add(count, lo, hi, np.asarray(points), g)
    ov.fold(acc, k, count, lo, hi, OPT)


def fixture():
    acc = ov.reset((2, 4))
    add(
        acc,
        1,
        [[-0.25, 0.3, 10.0]] * 3
        + [[0.1, 0.2, 5]] * 4
        + [[1.1, 0.2, 7]] * 2
        + [[2.2, 0.2, 0]] * 4,
    )
    add(
        acc,
        2,
        [[-0.5, 0.3, 11.1]] * 3
        + [[0.4, 0.2, 6]] * 5
        + [[1.7, 0.1, 2]] * 3
        + [[0.7, 1.4, 6]] * 3,
    )
    add(acc, 3, [[0.2, 0.2, 4.8]] * 3 + [[0.5, 0.2, 5.4]] + [[2.1, 1.4, 7.0]] * 2)
    return ov.finish(acc)


def test_multigroup_and_mixed_height():
    z = fixture()
    assert z["groups"].tolist() == [[2, 3, 2, 1], [0, 1, 0, 1]]
    assert z["owner"].tolist() == [[1, 2, 2, 1], [0, 2, 0, 3]]
    assert z["density"].tolist() == [[6, 13, 5, 4], [0, 3, 0, 2]]
    assert np.allclose(z["delta"][0, :3], [1.1, 1, 5])
    assert np.isnan(z["delta"][1]).all()
    assert z["flat"].tolist() == [[True, False, False, False], [False] * 4]
    assert z["transition"].tolist() == [
        [True, True, True, True],
        [False, False, False, True],
    ]


def test_ties_edges_and_diagonal_contacts():
    assert not ov.edge_cells(np.array([[1, 0], [0, 2]])).any()
    assert not ov.edge_cells(np.array([[1, 1], [1, 1]])).any()
    assert ov.edge_cells(np.array([[1, 2], [0, 0]])).tolist() == [
        [True, True],
        [False, False],
    ]


def test_overlap_summary_includes_no_points_and_empty_subsets():
    z = fixture()
    r = ov.summarize(z, np.array([[5, 7, 7, 0], [3, 1, 1, 3]]), 0.25, OPT, 3)
    assert r["E"]["by_group_count_m2"] == [0.5, 0.5, 0.5, 0.25]
    assert r["E"]["overlap"]["above"] == 2
    assert r["E"]["overlap"]["cells"] == 3
    assert r["EC"]["flat"]["median_m"] is None
    assert r["EC"]["flat"]["cells"] == 0
    assert r["outside"]["flat"]["above"] == 1


def test_no_extrapolating_points_outside():
    with pytest.raises(ValueError):
        add(ov.reset((2, 4)), 1, [[-1.01, 0.0, 2.0]])
    with pytest.raises(ValueError):
        add(ov.reset((2, 4)), 1, [[3.0, 0.0, 2.0]])
    with pytest.raises(ValueError):
        add(ov.reset((2, 4)), 1, [[0.0, 0.0, np.inf]])


def test_drift_rejected():
    z = fixture()
    z["delta"][0, 2] = np.nan
    with pytest.raises(ValueError):
        ov.summarize(z, np.ones((2, 4)), 0.25, OPT, 3)
    acc = ov.reset((1, 1))
    with pytest.raises(ValueError):
        ov.fold(acc, 1, np.array([[1]]), np.array([[3]]), np.array([[2]]), OPT)
    with pytest.raises(ValueError):
        ov.limits(dict(OPT, min_support=1))
    with pytest.raises(ValueError):
        ov.limits(dict(OPT, delta_m=0.4))
    acc["density"][0, 0] = 3
    with pytest.raises(ValueError):
        ov.finish(acc)


def test_reject_swapped_or_duplicate_artifacts(tmp_path):
    from scratch.m3.rf.solve import publish
    from scratch.m3.train_workspace import digest

    parts = [dict(primary=[0], context=[1]), dict(primary=[1], context=[0])]
    publish(tmp_path / "plan.json", dict(names=["a", "b"], capacity=2, parts=parts))
    entries = [dict(cloud="a"), dict(cloud="b")]
    publish(
        tmp_path / "complete.json",
        dict(products=entries, binding=dict(plan=digest(tmp_path / "plan.json"))),
    )
    info = dict(inputs=[{"sha256": "same"}] * 2, mask="semantic", voxel_m=0.1)
    with pytest.raises(ValueError):
        ov.sources(tmp_path, info, tmp_path)
    sources = []
    binding = dict(plan=digest(tmp_path / "plan.json"))
    for i, name in enumerate(("a", "b")):
        (tmp_path / name).write_text(name)
        sha = digest(tmp_path / name)
        sources.append(dict(sha256=sha))
        entries[i].update(
            artifacts={name: sha}, binding=dict(binding, block=f"b{i:02d}")
        )
        publish(tmp_path / f"b{i:02d}.done.json", entries[i])
    publish(tmp_path / "complete.json", dict(products=entries, binding=binding))
    hashes = {"cloud.py": digest(ov.Path(ov.cloud.__file__))}
    for name in ("coverage_masks.npz", "coverage_summary.json"):
        (tmp_path / name).write_text(name)
        hashes[name] = digest(tmp_path / name)
    info.update(inputs=sources, hashes=hashes)
    assert ov.sources(tmp_path, info, tmp_path) == [tmp_path / "a", tmp_path / "b"]
    with pytest.raises(ValueError, match="order"):
        ov.sources(tmp_path, dict(info, inputs=sources[::-1]), tmp_path)
    (tmp_path / "a").write_text("other")
    with pytest.raises(ValueError, match="bytes"):
        ov.sources(tmp_path, info, tmp_path)
