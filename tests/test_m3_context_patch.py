import numpy as np
import pytest

from scratch.m3.qa import context_patch as cp


def test_candidate_only_replaces_water_with_pavement_and_keeps_face_ids():
    ids = np.array([1, 3, 3, 0, 5, 4])
    d = np.array([6, 2, 2, 0, 5, 1])
    lab = np.full(6, 6)
    ev = np.array([1, 1, 1, 2, 1, 1])
    assert cp.patch_faces(ids, d, lab, ev).tolist() == [3]
    assert (lab == 6).all()
    for y in (d[:-1], np.array([6, 0, 2, 0, 5, 1]), -d):
        with pytest.raises(ValueError):
            cp.patch_faces(ids, y, lab, ev)
    lab[1] = 1
    with pytest.raises(ValueError):
        cp.patch_faces(ids, d, lab, ev)


def test_delta_rejects_a_changed_source_or_new_direct_evidence():
    faces = np.array([12, 18])
    prior = np.array([1, 2])
    p = dict(
        source_face=faces,
        old=np.array([6, 6]),
        old_evidence=prior,
        label=np.array([2, 2]),
        evidence=np.array([2, 2]),
    )
    cp.verify_delta(p, faces, prior)
    for k in list(p) + ["extra"]:
        with pytest.raises(ValueError):
            cp.verify_delta({**p, k: np.ones(2, int)}, faces, prior)


def test_mask_replay_keeps_no_reference_and_all_disagreements():
    m = np.zeros((8, 8, 8), int)
    m[0, 6, 2] = 33
    m[6, 6, 2] = 5
    m[1, 6, 2] = 11
    m[2, 6, 2] = 8
    m[6, 6, 6] = 90
    s = cp.audit_matrix(m, m.sum(2))
    assert s["net_agreement"] == 3
    assert s["changed"] == 24 and s["no_reference"] == 33
    assert s["gained"] == 8 and s["lost"] == 5
    with pytest.raises(ValueError, match="baseline"):
        cp.audit_matrix(m, m.sum(2) + 1)
    m[0, 6, 4] = 17
    with pytest.raises(ValueError, match="unrelated"):
        cp.audit_matrix(m, m.sum(2))
