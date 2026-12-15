import json

import numpy as np
import pytest

from scratch.m3.regional import compare, prepare


def test_compare_requires_exact_raw_replay(tmp_path):
    a, b, report = [tmp_path/f for f in ("a.npz", "b.npz", "diff.json")]
    fields = dict(label_id=[1], face_order_sha1=["a"], evidence_type=[1], weight_best=[2.])
    np.savez(a, **fields)
    np.savez(b, **fields, new_attribute=[0])
    assert compare(a, b, report)["changed"] == []
    np.savez(b, **dict(fields, weight_best=[2.00000001]))
    with pytest.raises(ValueError, match="weight_best"):
        compare(a, b, report)
    assert json.loads(report.read_text())["changed"] == ["weight_best"]
    np.savez(b, **dict(fields, label_id=np.array([1], dtype=np.uint8)))
    with pytest.raises(ValueError, match="label_id"):
        compare(a, b, report)


def test_selection_binding_before_merge(tmp_path):
    inputs = tmp_path/"inputs"
    inputs.mkdir()
    (inputs/"selection.json").write_text(json.dumps({"tables":{"L2":{"sha256":"bad"}}}))
    (inputs/"L2.csv").write_text("changed")
    with pytest.raises(ValueError, match="selection mismatch"):
        prepare(tmp_path, "L2", tmp_path/"out", "v", "c")
    assert not (tmp_path/"out").exists()
