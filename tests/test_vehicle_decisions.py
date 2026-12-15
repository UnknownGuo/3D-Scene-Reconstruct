import numpy as np
import pytest
from pathlib import Path
from scratch.m4.vehicle import decisions as d, review_cards as cards


def test_rotate_front_right_and_keep_vertical_up():
    img = np.full((100, 190, 3), 153, "u1")
    uv = np.array(
        [
            [40, 60],
            [80, 85],
            [40, 80],
            [55, 65],
            [44, 83],
            [35, 40],
            [99, 88],
            [45, 21],
        ],
        float,
    )
    for flip in [1, -1]:
        corners = uv * [flip, 1]
        _, mat = cards.normalize(img, corners, 214, 128)
        warped = corners @ mat[:, :2].T + mat[:, 2]
        assert warped[1, 0] > warped[0, 0] and abs(warped[1, 1] - warped[0, 1]) < 1.0e-5
        assert warped[2, 1] < warped[3, 1]
    with pytest.raises(ValueError, match="axis"):
        cards.normalize(img, np.zeros((7, 2)), 214, 128)


def test_vision_does_not_override_geometry():
    opinion = dict(body="suv", front="R")
    item = dict(reasons=[], heading=dict(resolved=True, best=0))
    assert d.decide(opinion, {"suv": item}) == ("check", 0)
    assert d.decide(dict(opinion, front="L"), {"suv": item})[0] == "front_conflict"
    assert d.decide(dict(opinion, front="?"), {"suv": item})[0] == "review_uncertain"
    assert (
        d.decide(opinion, {"suv": dict(item, reasons=["mask_fit"])})[0]
        == "incompatible_geometry"
    )
    assert d.decide(opinion, {"sedan": item})[0] == "incompatible_geometry"
    assert d.decide(None, {"suv": item})[0] == "no_geometry"


def test_check_photo_refused_before_read():
    with pytest.raises(ValueError, match="check photo"):
        cards.card(
            Path("."), dict(task="check", file="missing"), None, None, None, 100, 100
        )
