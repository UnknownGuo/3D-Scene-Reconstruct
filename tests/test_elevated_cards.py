import numpy as np
import pytest
from scratch.m3.qa.elevated_cards import strata


def test_cards_abstentions_included_and_out_of_scope_edits_rejected():
    raw = np.array([0, 2, 4, 5, 2, 1, 7])
    out = np.array([0, 3, 0, 1, 0, 1, 7])
    ids = np.array([1, 2, 3, 4])
    s = strata(raw, out, ids)
    assert [v.sum() for v in s.values()] == [1, 1, 1, 1]
    assert np.array_equal(np.sum(list(s.values()), axis=0), raw != out)
    with pytest.raises(ValueError):
        strata(raw, out, ids[:-1])
    bad = out.copy()
    bad[0] = 1
    with pytest.raises(ValueError):
        strata(raw, bad, np.arange(5))
