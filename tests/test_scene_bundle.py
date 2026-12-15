import json

import numpy as np
import pytest

from scratch.m3.qa.scene_bundle import validate, groups, check_package
from scratch.m3.refine.bind_surface import write_mesh


def fixture():
    return dict(
        label_id=np.array([1, 1, 0, 7]),
        evidence_type=np.array([1, 2, 0, 1]),
        building_instance_id=np.array([1, 1, 0, 0]),
        vehicle_instance_id=np.array([0, 0, 0, 1]),
        valid_view_count=np.array([4, 3, 0, 4]),
        visible_view_count=np.array([7, 3, 2, 4]),
        class_view_count=np.array([3, 1, 0, 4]),
        confidence=np.array([0.8, 0.1, 0.0, 1.0]),
        source_label_id=np.array([1, 2, 5, 7]),
        source_evidence_type=np.array([1, 1, 2, 1]),
        roof_abstained=np.array([False, False, True, False]),
        roof_inferred=np.array([False, True, False, False]),
    )


def test_exact_face_grouping():
    out = list(groups(np.array([0, 2, 0, 1, 2, 1, 3, 0])))
    assert [(k, v.tolist()) for k, v in out] == [(1, [3, 5]), (2, [1, 4]), (3, [6])]
    assert not list(groups(np.zeros(5)))


def test_hand_off_rejects_fabricated_evidence():
    validate(fixture(), 4)
    for field, pos, value in [
        ("evidence_type", 1, 1),
        ("source_label_id", 0, 6),
        ("roof_inferred", 2, True),
        ("class_view_count", 3, 5),
        ("vehicle_instance_id", 0, 1),
        ("vehicle_instance_id", 3, 9),
        ("label_id", 2, 1),
        ("confidence", 0, np.nan),
    ]:
        a = fixture()
        a[field][pos] = value
        with pytest.raises(ValueError):
            validate(a, 4)


def test_package_source_winding_and_masks(tmp_path):
    v = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]])
    f = np.array([[0, 1, 2], [1, 3, 2]])
    meta = dict(
        kind="building",
        instance_id=4,
        status="accepted",
        n_faces=1,
        mask_type="no_supported_view",
        best_view=None,
        mask_px=0,
    )
    (tmp_path / "stats.json").write_text(json.dumps(meta))
    (tmp_path / "source_faces.csv").write_text("source_face_index\n1\n")
    write_mesh(tmp_path / "mesh.ply", v[1:], np.array([[0, 2, 1]]))

    def check(tri):
        return check_package(tmp_path, v, tri, "building", 4, np.array([1]), {})

    assert check(f) == meta
    with pytest.raises(ValueError, match="geometry"):
        check(f[:, ::-1])
    (tmp_path / "mask.png").write_bytes(b"x")
    with pytest.raises(ValueError, match="empty view"):
        check(f)
    (tmp_path / "source_faces.csv").write_text("source_face_index\n1\n99\n")
    with pytest.raises(ValueError, match="identity"):
        check(f)
