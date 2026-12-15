import numpy as np
import pytest
from scratch.m3.qa import whole_face_review as wf


def test_cells_ignore_touching_edges_and_winding():
    tri = np.array([[[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]])
    for q in (tri, tri[:, ::-1], np.roll(tri, 1, axis=1)):
        src, y, x = wf.cells(q, (3, 3))
        assert src.tolist() == [0, 0, 0] and list(zip(y, x)) == [(0, 0), (0, 1), (1, 0)]
    for q in (tri - 1, tri * 2, tri * 0, tri + np.nan):
        with pytest.raises(ValueError):
            wf.cells(q, (3, 3))


def test_projection_cannot_skip_a_thin_crossing_between_vertices():
    tri = np.array([[[0.0, 0.9], [3.0, 0.9], [1.5, 1.1]]])
    src, y, x = wf.cells(tri, (2, 3))
    assert set(zip(y, x)) == {(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)}
    assert len(src) == 6


def test_vertex_touch_is_not_a_connected_surface():
    f = np.array([[1, 4, 7], [7, 4, 8], [7, 8, 9], [9, 2, 0], [2, 0, 10]])
    seed = np.array([True, False, False, False, False])
    assert wf.anchored(f, seed).tolist() == [True, True, True, False, False]
    with pytest.raises(ValueError):
        wf.anchored(f, seed & False)


def test_all_overlapping_cells_need_evidence_and_ground():
    xyz = np.array([[[0, 0, 4.0], [1, 0, 4.0], [0.75, 1, 4.0]]])
    hit = (np.array([0, 0]), np.array([0, 0]), np.array([0, 1]))
    mask = np.ones((1, 2), bool)
    terrain = {k: np.zeros(mask.shape) for k in ("nearest", "spread", "terrain")}
    relief = dict(max_nearest_m=9, max_spread_m=0.7, min_gap_m=3)
    lim = dict(ground_delta_m=0.6)

    def chosen(k):
        return wf.select_heights(xyz, hit, mask, terrain, k, relief, lim)[1].item()

    assert chosen("building") and not chosen("paving")
    mask[0, 1] = False
    assert not chosen("building")
    mask[0, 1] = True
    xyz[0, 0, 2] = 3.0
    assert not chosen("building")
    xyz[:, :, 2] = 0
    assert chosen("paving")
    terrain["nearest"][0, 0] = 10
    assert not chosen("paving")
    with pytest.raises(ValueError):
        chosen("vehicle")
