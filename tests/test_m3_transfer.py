import numpy as np
import pytest
from scratch.m3.qa.transfer import agreement, independent


def test_no_fit_transfer_requires_disjoint_names_and_parameters():
    def study(i, name, radius=35):
        return dict(cams=[(i, name)], info=dict(options={"radius": radius}))

    a = study(1, "a.jpg")
    independent(a, study(2, "b.jpg"))
    for b in [
        study(1, "b.jpg"),
        study(2, "a.jpg"),
        study(5, "b.jpg"),
        study(10, "b.jpg"),
        study(2, "b.jpg", 10),
    ]:
        with pytest.raises(ValueError):
            independent(a, b)


def test_unrepresented_anchor_class_has_no_claimed_rate():
    ref = np.array([1, 2, 3, 4])
    pred = np.array([1, 3, 3, 4])
    assert agreement(ref, pred, ref < 4)["per_class"] == [1.0, 0.0, 1.0, None]
    assert agreement(ref, pred, ref < 1)["agreement"] is None
    with pytest.raises(ValueError):
        agreement(ref, pred - 1, ref > 0)
