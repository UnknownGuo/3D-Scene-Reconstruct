import cv2
import numpy as np
import pytest
from scratch.m3.qa.heldout_tracks import components, triangulate


def test_discard_two_camera_and_ambiguous_components():
    a = np.array(
        [
            [5, 15, 1, 0],
            [15, 25, 0, 0],
            [5, 25, 1, 0],
            [5, 15, 2, 1],
            [15, 25, 1, 2],
            [5, 25, 3, 2],
            [15, 25, 3, 4],
        ]
    )
    nodes, group, links, stats = components(a)
    assert nodes.tolist() == [[5, 1], [15, 0], [25, 0]]
    assert group.tolist() == [0, 0, 0] and links.tolist() == [3]
    assert stats["eligible"] == stats["two_camera"] == stats["conflicting"] == 1
    with pytest.raises(ValueError, match="duplicate"):
        components(np.vstack([a, a[:1]]))


def test_triangulate_known_and_reject_reprojection_errors():
    points = np.array(
        [[0.0, 1.0, 12.0], [2.0, 0.5, 9.0], [1.0, 1.0, 30.0], [0.0, 0.0, -12.0]]
    )
    views = {}
    for gi, x in zip([5, 15, 25], [-2.0, 0.0, 3.0]):
        c = np.array([x, 0.0, 0.0])
        k = np.diag([950.0, 1000.0, 1.0])
        k[:2, 2] = [600, 420]
        p = points - c
        uv = cv2.projectPoints(p, np.zeros(3), np.zeros(3), k, None)[0][:, 0]
        views[gi] = dict(
            uv=uv,
            ray=p / np.linalg.norm(p, axis=1, keepdims=True),
            center=c,
            K=k,
            D=np.zeros(4),
            rotation=np.eye(3),
        )
    views[25]["uv"][1, 0] += 5
    views[5]["uv"][2, 0] += 3.9
    views[15]["uv"][2, 0] += 3.9
    edges = np.asarray([(i, j, k, k) for i, j in ((5, 15), (15, 25)) for k in range(4)])
    nodes, g, _, _ = components(edges)
    result, ok = triangulate(views, nodes, g, 4.0, 2.5)
    assert ok.tolist() == [True, False, False, False]
    assert len(result["xyz"]) == 1 and np.allclose(result["xyz"][0], points[0])
    assert np.max(result["error_px"]) < 1e-7
    assert result["track"].tolist() == [0, 0, 0]
    assert result["gi"].tolist() == [5, 15, 25]
    assert result["weakest_axis_m_per_px"][0] > 0.0
