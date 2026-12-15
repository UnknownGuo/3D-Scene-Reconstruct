import json
import numpy as np
import pytest
from scratch.m3.qa import paving_blend as pb


def make(tmp_path, ids=(1, 3), delta=None, meta=None):
    q = dict(
        label_id=np.array([0, 5, 7, 5, 2], "u1"),
        evidence_type=np.array([0, 1, 1, 2, 1], "u1"),
        vehicle_candidate_id=np.array([0, 0, 6, 0, 0], "i4"),
        building_instance_id=np.zeros(5, "i4"),
    )
    a = dict(
        source_face=np.asarray(ids),
        old_evidence=np.array([1, 2], "u1"),
        old=np.array([5, 5], "u1"),
        label=np.array([2, 2], "u1"),
        evidence=np.array([2, 2], "u1"),
    )
    paths = tmp_path / "p.npz", tmp_path / "r.json"
    np.savez(paths[0], **(a | (delta or {})))
    data = dict(
        split="train",
        bound=dict(product="base"),
        patch=pb.io.sha(paths[0]),
        projection=dict(outside=0),
        evidence=2,
        steps=dict(anchored=2),
    )
    paths[1].write_text(json.dumps(data | (meta or {})))
    return (*paths, "base", q)


def test_paving_representative_parent_only(tmp_path):
    args = make(tmp_path)
    ids, sha = pb.read_delta(*args)
    q = args[-1]
    assert sha == pb.io.sha(args[0])
    parents = np.array([0, 2, 3, 4])
    old = {k: v[parents] for k, v in q.items()}
    full, light, count = pb.apply_copy(q, old, parents, ids)
    assert count == 1
    assert full["label_id"].tolist() == [0, 2, 7, 2, 2]
    assert full["evidence_type"].tolist() == [0, 2, 1, 2, 1]
    assert q["label_id"].tolist() == [0, 5, 7, 5, 2]
    assert q["evidence_type"].tolist() == [0, 1, 1, 2, 1]
    assert old["label_id"].tolist() == [0, 7, 5, 2]
    assert light["label_id"].tolist() == [0, 7, 2, 2]
    assert np.array_equal(full["vehicle_candidate_id"], q["vehicle_candidate_id"])
    with pytest.raises(ValueError):
        pb.apply_copy(q, old, parents[::-1], ids)
    old["label_id"][0] = 5
    with pytest.raises(ValueError):
        pb.apply_copy(q, old, parents, ids)


def test_bad_patch_rejected(tmp_path):
    for a in ((1, 1), (3, 1), (-2, 3), (0, 3), (1, 2), (1, 5), (1.0, 3.0), (1,)):
        with pytest.raises(ValueError):
            pb.read_delta(*make(tmp_path, ids=a))
    for k, v in (
        ("old", [1, 5]),
        ("evidence", [1, 1]),
        ("old_evidence", [2, 2]),
        ("label", [2, 1]),
        ("old", [5]),
    ):
        with pytest.raises(ValueError):
            pb.read_delta(*make(tmp_path, delta={k: np.array(v, "u1")}))
    for m in (
        dict(split="test"),
        dict(bound={"product": "other"}),
        dict(patch="bad"),
        dict(projection={"outside": 1}),
        dict(evidence=1),
    ):
        with pytest.raises(ValueError):
            pb.read_delta(*make(tmp_path, meta=m))


def test_never_overwrite_a_release(tmp_path):
    with pytest.raises(ValueError):
        pb.run(None, None, None, None, tmp_path / "A_macro7.blend")
    for file in ("A_paving_review.json", "A_paving_review.blend"):
        path = tmp_path / file
        path.write_text("keep")
        with pytest.raises(ValueError):
            pb.run(None, None, None, None, path.with_suffix(".blend"))
        assert path.read_text() == "keep"
        path.unlink()
