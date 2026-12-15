from pathlib import Path
import json
import numpy as np
import pytest
from scratch.m4.building import panes, windows, pane_cards

P = json.loads(Path(panes.__file__).with_suffix(".json").read_text())
DETECT = json.loads(Path(windows.__file__).with_suffix(".json").read_text())


def test_reject_occluded_outsize_and_duplicate():
    m = np.ones((100, 100), bool)
    m[:30] = False
    found = windows.bounds(
        np.array(
            [
                [0, 0, 12, 12],
                [50, 33, 75, 64],
                [49, 31, 74, 65],
                [10, 36, 12, 39],
                [0, 10, 96, 100],
            ]
        ),
        np.array([0.7, 0.46, 0.61, 0.9, 0.45]),
        m,
        np.ones_like(m),
        0.1,
        DETECT,
    )
    assert len(found) == 1 and found[0]["score"] == pytest.approx(0.61)
    assert windows.bounds([[50, 33, 75, 64]], [0.5], m, ~m, 0.1, DETECT) == []
    with pytest.raises(ValueError):
        windows.bounds([[1, 2, 3, np.nan]], [0.45], m, m, 0.1, DETECT)


def test_distant_sectors_only_with_actual_observations():
    shape = (80, 60)
    w = [
        dict(score=0.63, box=[11, 12, 25, 28]),
        dict(score=0.52, box=[10, 42, 26, 58]),
        dict(score=0.41, box=[36, 40, 52, 55]),
    ]
    record = dict(views=[dict(sector=k, windows=w) for k in (-1, 0, 1, 2)])
    g = np.broadcast_to([21, 37, 44], shape + (3,)).copy()
    z = dict(gi=g[:, :, 0].copy(), candidate=np.ones(shape, bool), sector_gi=g)
    mask = panes.evidence(z, record, 0.1, P)
    assert list(mask[17, 17]) == [True] * 3
    assert list(mask[48, 41]) == [True, True, False]
    assert not mask[12, 11].any()
    g[:, :, 2] = -1
    assert list(panes.evidence(z, record, 0.1, P)[17, 17]) == [True, False, False]
    g[:, :, 2] = 21
    with pytest.raises(ValueError, match="duplicated"):
        panes.evidence(z, record, 0.1, P)


def test_wall_assignment_preserves_evidence_and_changes_only_whole_faces():
    src = dict(
        fid=np.array([22, 61, 63, 90, 95]),
        body=np.array([1, 0, 1, 1, 1], bool),
        facade=np.array([1, 1, 1, 0, 1], bool),
        evidence=np.array([1, 1, 2, 1, 1]),
    )
    face = np.tile(src["fid"], (6, 1))
    field = np.ones(face.shape + (3,), bool)
    field[3:, 4, :] = False
    data = panes.aggregate(src, [(face, np.ones_like(face, bool), field)], P)
    np.testing.assert_array_equal(data["tags"].sum(1), [3, 0, 0, 0, 0])
    assert data["eligible"].sum() == 2
    with pytest.raises(ValueError, match="off-wall"):
        panes.aggregate(src, [(face, np.zeros_like(face, bool), field)], P)


def test_strata_and_unreadable_counted():
    report = pane_cards.tabulate(np.array([0, 1, 2, 3, 3, 2]), "ssw?wo")
    assert report["nested_on_sample"]["separated"] == dict(w=2, s=0, o=1, **{"?": 1})
    assert report["strata"]["single"]["s"] == 1
    with pytest.raises(ValueError):
        pane_cards.tabulate(np.array([1]), "")
