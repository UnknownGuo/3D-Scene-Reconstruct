import numpy as np
import pytest
from scratch.m3.qa import whole_face_validation as val


def test_building_changes_unknown_to_agreement_or_conflict_never_loss():
    x = np.zeros((8, 8, 8), int)
    x[0, 0, 1] = 7
    x[1, 0, 1] = 3
    x[3, 0, 1] = 2
    x[4, 4, 4] = 4
    a = val.audit(x, x.sum(2), 0, 1)
    assert (
        a["changed"] == 5
        and a["gained"] == 3
        and a["lost"] == 0
        and a["no_reference"] == 7
    )
    assert a["net_conflict"] == 2 and a["net_unknown"] == -5 and a["agree_after"] == 7
    x[0, 2, 1] = 1
    with pytest.raises(ValueError):
        val.audit(x, x.sum(2), 0, 1)
    with pytest.raises(ValueError):
        val.audit(x, x.sum(2) + 1, 0, 1)


def test_paving_loss_is_a_change_not_unknown():
    x = np.zeros((8, 8, 8), int)
    x[6, 6, 2] = 9
    x[2, 6, 2] = 6
    x[1, 6, 2] = 4
    a = val.audit(x, x.sum(2), 6, 2)
    assert a["gained"] == 6 and a["lost"] == 9 and a["net_agreement"] == -3
    assert a["net_conflict"] == 3 and a["net_unknown"] == 0


def test_keep_add_withdraw_strata_have_no_shared_face():
    changes = {
        k: (np.array(v),)
        for k, v in zip(
            ["paving_centres", "paving_whole", "building_centres", "building_whole"],
            [[1, 2], [2, 3], [4, 5], [5, 6]],
        )
    }
    groups, ids, bins = val.strata(changes)
    assert groups["building_retained"].tolist() == [5] and groups[
        "paving_withdrawn"
    ].tolist() == [1]
    assert ids.tolist() == [2, 3, 1, 5, 6, 4] and bins.tolist() == list(range(1, 7))
    changes["building_whole"][0][0] = 2
    with pytest.raises(ValueError):
        val.strata(changes)


def test_candidate_requires_sorted_faces_baseline_and_inference():
    a = np.array([0, 1])
    z = np.zeros(2, np.uint8)
    ones = np.ones(2, np.uint8)
    d = dict(source_face=a, old=z, old_evidence=z, label=ones, evidence=ones * 2)
    assert np.array_equal(val.changes(d, z, z, 0, 1), a)
    for k, x in (
        ("source_face", a[::-1]),
        ("old", ones),
        ("label", z),
        ("old_evidence", ones),
        ("evidence", ones),
        ("extra", z),
    ):
        with pytest.raises(ValueError):
            val.changes({**d, k: x}, z, z, 0, 1)
