import numpy as np
import pytest

from scratch.m3.qa import instance_scene as model
from scratch.m3.qa.instance_blend import linear


def sample():
    rows = [
        [1, 1, 7, 0],
        [7, 2, 0, 2],
        [0, 0, 0, 0],
        [1, 2, 7, 0],
        [1, 1, 0, 0],
        [7, 1, 0, 0],
        [4, 1, 0, 0],
        [7, 1, 0, 121],
    ]
    return dict(
        zip(
            (
                "label_id",
                "evidence_type",
                "building_instance_id",
                "vehicle_candidate_id",
            ),
            np.array(rows, "i4").T,
            strict=True,
        )
    )


def test_original_id_and_zero_id_are_distinct():
    group = model.grouping(sample())
    np.testing.assert_array_equal(group, [14, -2, 0, 14, 1, 7, 4, -121])
    keep = np.ones(len(group), bool)
    keep[[0, 2]] = False
    parts = dict(model.parts(group, keep))
    np.testing.assert_array_equal(
        np.sort(np.concatenate(list(parts.values()))), np.flatnonzero(keep)
    )
    np.testing.assert_array_equal(parts[14], [3])
    opts = model.options()
    assert model.key_style(14, opts)[:2] == ("B", 7)
    assert model.key_style(-121, opts)[:2] == ("V", 121)
    assert model.key_style(7, opts)[:2] == ("C", 7)
    rgb = model.palette(group, opts)
    np.testing.assert_array_equal(rgb[0], rgb[3])
    np.testing.assert_array_equal(linear("0000ff"), [0.0, 0.0, 1.0])


@pytest.mark.parametrize(
    "field,index,value",
    [
        ("label_id", 0, 2),
        ("vehicle_candidate_id", 0, 1),
        ("building_instance_id", 1, -1),
        ("evidence_type", 2, 1),
        ("label_id", 2, 8),
    ],
)
def test_no_cross_category_or_unbound_ids(field, index, value):
    data = sample()
    data[field][index] = value
    with pytest.raises(ValueError):
        model.grouping(data)


def test_frame_basis_and_crop():
    for frames in model.options()["frames"].values():
        for v in frames:
            mat = model.basis(v[6], v[7])
            np.testing.assert_allclose(mat @ mat.T, np.eye(3), atol=1.0e-12)
            assert np.linalg.det(mat) == pytest.approx(1)
    p = np.array([[1.0, 0.0, 2.0], [1.0, 0.2, 2.0], [1.0, 0.0, 3.0], [12.0, 0.0, 1.0]])
    f = np.array([[0, 1, 2], [0, 1, 3]])
    view = ["toy", 0, 0, 0, 4, 4, 0, 90, 200, False]
    np.testing.assert_array_equal(model.crop(p, f, view), [True, False])
    np.testing.assert_array_equal(model.crop(p, f, view, pad=4), [True, True])
