import numpy as np
import pytest

from scratch.m3.qa.disagreements import counts


def test_explicit_abstention_not_scored_as_error_or_match():
    read = np.array([1, 2, 3, 0, 0])
    assert counts(read, np.array([1, 0, 1, 0, 3])) == dict(
        agreement=1, disagreement=1, abstain=1, unclear=2
    )
    with pytest.raises(ValueError):
        counts(read, np.array([1, 2, 3, 0, 0]))
    with pytest.raises(ValueError):
        counts(read, np.ones(4))
