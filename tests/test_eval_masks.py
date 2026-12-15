from pathlib import Path
import numpy as np
import pytest
from scratch.m4 import evaluation, eval_masks


def test_eval_only_different_from_training_archive():
    lab = np.array([[1, 7], [7, 0]], "u1")
    data = dict(
        gi=np.array(185),
        label=lab,
        vehicles=np.packbits((lab == 7)[None], axis=-1),
        boxes=np.array([[7, 0.45, 0.88, 1, 1, 2, 2]]),
        confidence=np.ones_like(lab),
        agreement=np.ones_like(lab),
    )
    assert eval_masks.check(data, 185) == 1
    for bad, k in [
        (dict(data, gi=np.array(181)), 181),
        (dict(data, vehicles=np.zeros((0, 2, 1))), 185),
        (dict(data, label=np.full_like(lab, 8)), 185),
    ]:
        with pytest.raises(ValueError, match="evaluation arrays"):
            eval_masks.check(bad, k)


def test_consistency_mask_priority_and_confidence():
    m = np.array([[1, 1], [0, 1]], bool)
    n = np.array([[0, 1], [1, 1]], bool)
    labels, sc, q = eval_masks.compose(
        [(m, 1, 10, 0.7, 0.81), (n, 2, 4, 0.8, 0.9), (m & n, 7, 12, 0.5, 0.86)], m.shape
    )
    assert labels.tolist() == [[1, 7], [2, 7]]
    assert sc[0, 1] == pytest.approx(0.5)
    assert q[1, 0] == pytest.approx(0.9)
    with pytest.raises(ValueError):
        eval_masks.compose([(m, 1, 10, np.nan, 0.91)], m.shape)


def test_photo_content_drift_fails_before_decode(tmp_path):
    f = Path(tmp_path) / "test.jpg"
    f.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        evaluation.photo((None, f, "untrusted"))
