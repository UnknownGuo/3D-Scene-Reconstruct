import numpy as np
import pytest

from scratch.m3.qa import empty_columns as ec


def test_uses_last_geometric_limits():
    def part(n, z):
        return (
            "Processing view 1 / 2 for "
            + n
            + "\n] depth_min: "
            + str(z)
            + "\n] depth_max: 80.5\n"
        )

    data = part("x", 10) + part("y", 20) + part("y", 40) + part("x", 30)
    assert ec.frame_limits(data, ["x", "y"]) == dict(x=(30, 80.5), y=(40, 80.5))
    for wrong in [
        data + part("x", 12),
        data.replace("for x", "for y"),
        data.replace("30\n", "90\n"),
    ]:
        with pytest.raises(ValueError):
            ec.frame_limits(wrong, ["x", "y"])


def test_interval_before_projection_and_foreground():
    v = ec.zero(6)
    z = np.array([40, 20, 30, 20, 10])
    d = np.array([[30.0, 20, 0, 18, 11]])
    norm = np.zeros((3, 1, 5))
    norm[2] = 1
    uv = np.column_stack([np.arange(5) + 0.5, np.full(5, 0.5)])
    ec.sightline(
        v, np.arange(5), z, uv, d, norm, (10, 30), np.array([1, 1, 0.5, 0.5]), 3
    )
    assert v["inside"].tolist() == [1, 1, 1, 1, 1, 0]
    assert v["in_range"].tolist() == [0, 1, 1, 1, 1, 0]
    assert v["available"].tolist() == [0, 1, 0, 1, 1, 0]
    assert v["nearer"].tolist() == [0, 0, 0, 1, 0, 0]
    assert v["similar"].tolist() == [0, 1, 0, 0, 0, 0]
    a = ec.summary(v, 3)
    assert a["partition"] == dict(
        no_frame=1, no_in_range=1, no_measure=1, all_nearer=1, other_measure=2
    )
    assert a["multiple_all_nearer"] == 0


def test_invalid_nested_counts_rejected():
    v = ec.zero(2)
    v["in_range"][1] = 1
    with pytest.raises(ValueError):
        ec.summary(v, 1)
    v = ec.zero(2)
    for x in v.values():
        x[1] = 45000
    with pytest.raises(ValueError):
        ec.summary(v, 1)


def test_disconnected_by_corner_and_outside():
    reg = np.array([[1, 1, 3], [1, 1, 3], [1, 1, 3]])
    idx = np.array([0, 4, 5, 7, 8])
    v = ec.zero(len(idx))
    x = ec.clusters(reg, idx, v, "E", 2, 3)
    assert x["total"] == 9 and x["components"] == 2
    assert [q["cells"] for q in x["largest"]] == [4, 1]
    y = ec.clusters(reg, idx, v, "outside", 2, 3)
    assert y["summary"]["cells"] == 3 and y["largest"][0]["box"] == [1, 1, 2, 3]
    assert y["components"] == 2 and y["total"] == 6
    assert ec.clusters(reg, idx, v, "semantic", 2, 3)["largest"] == []
