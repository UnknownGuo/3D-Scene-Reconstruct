import numpy as np
import pytest
from types import SimpleNamespace

from scratch.m3.qa import paired_review as pr


def sample():
    return pr.transitions(
        *[
            np.array(x, dtype="u1")
            for x in (
                [1, 2, 2, 3, 0, 3, 1],
                [1, 2, 3, 1, 1, 0, 3],
                [0, 1, 2, 3, 0, 3, 7],
                [2, 1, 3, 4, 2, 3, 1],
            )
        ]
    )


def test_net_is_not_gross_and_no_reference_is_skipped():
    j = sample()
    assert j.sum() == 7
    assert pr.measure(j.sum(0)) == dict(
        reference=6,
        unchanged=0,
        changed=6,
        gained=3,
        lost=2,
        net_agreement=1,
        loss_to_unknown=1,
        loss_to_conflict=1,
        net_unknown=0,
        net_conflict=-1,
    )
    assert pr.measure(j[0])["reference"] == 0


def test_partition_and_exact_marginals():
    j = sample()
    zones = dict(EC=j, outside=j * 2, E=j * 3)
    info = {
        k: dict(
            raw={"confusion_ref_by_prediction": v.sum((0, 3))},
            product={"confusion_ref_by_prediction": v.sum((0, 2))},
        )
        for k, v in zones.items()
    }
    result = pr.reconcile(zones, info)
    assert result["E"]["total"]["reference"] == 18
    assert sum(result["E"]["by_reference_net"]) == 3
    with pytest.raises(ValueError, match="core"):
        pr.reconcile({**zones, "EC": j * 0}, info)
    info["outside"]["raw"]["confusion_ref_by_prediction"][0, 0] += 1
    with pytest.raises(ValueError, match="raw"):
        pr.reconcile(zones, info)


@pytest.mark.parametrize(
    "x", [(1, 1, 1, 2), (0, 1, 2, 0), (8, 3, 2, 1), (1, -1, 2, 3), (3, 4, 1, 7)]
)
def test_untracked_or_invalid(x):
    with pytest.raises(ValueError):
        pr.transitions(*[np.array([k]) for k in x])


def test_deterministic_strata():
    geom = SimpleNamespace(v=np.eye(3), f=np.array([[0, 1, 2]] * 6))
    args = (
        geom,
        np.array([0, 2, 2, 1, 3, 6]),
        np.array([True, False, True, True, True, False]),
        dict(seed=42, pool=1, per_label=1),
    )
    r = pr.select(*args)
    assert set(r) == {2, 3, 4}
    assert np.array_equal(r, pr.select(*args))
    geom.v[:] = 0
    with pytest.raises(ValueError, match="area"):
        pr.select(*args)
