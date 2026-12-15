import numpy as np
import pytest
from scratch.m3.qa import class_views, instance_scene as io, semantic_views
from scratch.m3.qa.preview_lod import collapse


def test_no_instance_recolouring_and_separate_void():
    opt = io.options()
    rgb = io.palette(np.array([1, 8, 19, 7, -1, -80, 0]), opt)
    np.testing.assert_array_equal(rgb[:3], np.tile(rgb[0], (3, 1)))
    np.testing.assert_array_equal(rgb[3:6], np.tile(rgb[3], (3, 1)))
    assert len(np.unique(rgb, axis=0)) == 3
    assert opt["class_names"][1] == "building" and opt["class_names"][7] == "vehicle"
    data = np.arange(8, dtype="u1")
    hit = np.array([[0, 1, 2, 3, 4, 5, 6, 7, -1]])
    col, counts = class_views.colorize(data, hit, opt)
    np.testing.assert_array_equal(counts, np.ones(9))
    np.testing.assert_array_equal(col[0, 0], [0, 0, 0])
    np.testing.assert_array_equal(col[0, -1], [255, 255, 255])
    assert len(np.unique(col[0], axis=0)) == 9
    with pytest.raises(ValueError):
        class_views.colorize(data, hit - 1, opt)


def test_same_camera_labels_match_top_view_palette():
    opt = io.options()
    hit = np.array([[1, 2, -1], [0, 1, 2]])
    lab = np.array([0, 1, 7], "u1")
    pack = dict(label_id=lab, evidence_type=np.array([0, 2, 1], "u1"))
    rgb = io.palette(np.array([0, 11, -5]), opt)
    layers, counts = semantic_views.channels(hit, pack, rgb, opt)
    np.testing.assert_array_equal(layers["semantic"], layers["instance"])
    np.testing.assert_array_equal(
        layers["semantic"], class_views.colorize(lab, hit, opt)[0]
    )
    assert counts["uncovered"] == 1 and counts["labels"][0] == 1
    with pytest.raises(ValueError):
        semantic_views.channels(hit + 1, pack, rgb, opt)


def test_vehicle_faces_survive_preview_only_clustering():
    v = np.array(
        [[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [1, 1, 1], [2, 1, 1], [1, 2, 1]], "f"
    )
    f = np.arange(6, dtype="i4").reshape(2, 3)
    q = dict(
        label_id=np.array([7, 1]),
        evidence_type=np.array([1, 1]),
        building_instance_id=np.array([0, 2]),
        vehicle_candidate_id=np.array([5, 0]),
    )
    x, y, a, ids = collapse(v, f, q, 1.6)
    np.testing.assert_array_equal(x[y], v[f])
    np.testing.assert_array_equal(ids, [0, 1])
    np.testing.assert_array_equal(io.grouping(a), [-5, 9])
    with pytest.raises(ValueError):
        collapse(v, f, q, 0)
