import numpy as np
import pytest

from scratch.m4.building import kit_ops, review

MAT = dict(material="concrete", thickness_m=0.35)
CONTACT = dict(main_contact_edges=1, main_touch_faces=1)


def source():
    return dict(
        v=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0], [0, 0, 1]], "f"),
        f=np.array([[0, 1, 2], [3, 2, 4]], "i4"),
        mapping=np.array([0, 1, 2, 0, 4]),
        vid=np.arange(5) + 61,
        fid=np.array([12, 39]),
        body=np.array([True, False]),
        facade=np.array([True, False]),
        label=np.array([1, 2]),
        evidence=np.array([1, 1]),
    )


def candidate(src):
    v, f, vid, meta = kit_ops.patch(src, True)
    return dict(
        v=v,
        f=f,
        vid=vid,
        **meta,
        material_index=np.array([2, 0]),
        normal=np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], "f"),
    )


def test_exact_merge_and_illegal_map():
    a = source()
    b = candidate(a)
    assert len(b["v"]) == 4
    np.testing.assert_array_equal(b["v"][b["f"]], a["v"][a["f"]])
    bad, val = review.inspect(a, b, a["mapping"], MAT, MAT, CONTACT)
    assert bad == [] and val["moved_corners"] == 0 and val["edges"]["shared"] == 1
    a["v"][3, 0] = 1.0e-8
    with pytest.raises(ValueError, match="unsafe"):
        kit_ops.patch(a, True)
    assert len(kit_ops.patch(a, False)[0]) == 5


@pytest.mark.parametrize(
    "mutation,error",
    [
        ("position", "changed_triangle"),
        ("flip", "normal_or_area"),
        ("orientation", "normal_or_area"),
        ("thickness", "material_or_thickness"),
        ("material", "material_or_thickness"),
        ("floating", "suspended_main_body"),
        ("split", "unapproved_mapping_or_owner"),
        ("fid", "face_metadata"),
        ("evidence", "face_metadata"),
        ("nan", "illegal_geometry"),
        ("index", "illegal_geometry"),
        ("normal_roundtrip", "normal_or_area"),
    ],
)
def test_hard_faults_always_rollback(mutation, error):
    a = source()
    z = candidate(a)
    m = MAT.copy()
    ground = CONTACT.copy()
    if mutation == "position":
        z["v"][0, 1] = 0.00001
    elif mutation == "flip":
        z["normal"][1] *= -1
    elif mutation == "orientation":
        z["f"][1] = z["f"][1, ::-1]
    elif mutation == "thickness":
        m["thickness_m"] = 0.07
    elif mutation == "material":
        m["material"] = "glass"
    elif mutation == "floating":
        ground["main_contact_edges"] = 0
    elif mutation == "split":
        z["material_index"][0] = 0
    elif mutation in ("fid", "evidence"):
        z[mutation][0] += 1
    elif mutation == "nan":
        z["v"][1, 1] = np.nan
    elif mutation == "index":
        z["f"][0, 0] = -1
    elif mutation == "normal_roundtrip":
        z["normal"][0, 0] = 1.0e-7
    bad, _ = review.inspect(a, z, a["mapping"], m, MAT, ground)
    assert error in bad
    gate = review.decision(bad, 100, 0.0, 4)
    assert gate["level"] == 1 and gate["use"] == "checkpoint"


@pytest.mark.parametrize(
    "n,px,closed,level,state",
    [
        (0, 0.0, 4, 2, "rollback"),
        (100, 1.50001, 4, 2, "rollback"),
        (100, np.inf, 4, 2, "rollback"),
        (100, 1.5, 4, 3, "accept"),
        (100, 0.2, 4, 3, "accept"),
        (100, 0.0, 0, 3, "unchanged"),
    ],
)
def test_pixel_and_gain_gates(n, px, closed, level, state):
    gate = review.decision([], n, px, closed)
    assert gate["level"] == level and gate["result"] == state
    assert (gate["use"] == "candidate") == (state == "accept")


def test_visibility_excludes_other_objects(monkeypatch):
    cam = (
        1,
        "x",
        np.zeros(3),
        np.eye(3),
        np.array([[100.0, 0.0, 100.0], [0.0, 100.0, 100.0], [0.0, 0.0, 1.0]]),
        np.zeros(4),
        np.array([200, 200]),
    )
    p = np.array([[0.0, 0.0, 5.0], [0.1, 0.1, 5.0], [0.0, 0.0, -1.0]])
    q = p.copy()
    q[0, 0] = 0.1
    q[1, 0] = 10.0
    monkeypatch.setattr(
        review.holdout,
        "cast",
        lambda rt, ray: (np.array([41, 91]), np.array([5.0, 1.0])),
    )
    ix, change = review.in_view(cam, None, np.array([41, 42, 43]), p, q)
    assert list(ix) == [0] and change == pytest.approx(2.0)
    assert review.decision([], len(ix), change, 4)["result"] == "rollback"
