import numpy as np
import pytest
from scratch.m3.qa import ground_checks as c


def test_frozen_proposals_have_zone_and_controls():
    zones = np.repeat([3, 1], 4)
    lab = np.tile([2, 5, 0, 0], 2)
    n = np.tile([5, 5, 5, 2], 2)
    assert c.controls(zones, lab, n, 3).tolist() == list(range(1, 9))
    with pytest.raises(ValueError):
        c.controls(zones, lab, n * 0, 3)
    with pytest.raises(ValueError):
        c.controls(zones + 1, lab, n, 3)
    with pytest.raises(ValueError):
        c.controls(zones, np.full(8, 8), n, 3)


def test_no_proposal_not_counted_as_correct():
    visible = np.array([2, 5, 0, 3, 2, 0, 5])
    mask = np.array([1, 1, 1, 1, 0, 0, 0], bool)
    stat = c.totals(visible, mask)
    for k in ("gained", "lost", "still_wrong", "unclear", "still_soil_but_paved"):
        assert stat[k] == 1
    assert (
        stat["n"] == 7
        and stat["changed"] == 4
        and stat["original"] == stat["agree"] == 2
    )
    assert c.totals(visible[:0], mask[:0])["gained"] == 0
    with pytest.raises(ValueError):
        c.totals(visible, mask.astype(int))


def test_history_by_zone_checks_tags_and_ordinals():
    tags = [1, 8, 5, 2, 2]
    doc = dict(
        sample=[
            dict(
                ordinal=i + 1,
                group=k,
                block=1 + (k % 4),
                suggested=2 if k in (1, 5) else 0,
            )
            for i, k in enumerate(tags)
        ],
        groups=[
            dict(
                id=i,
                zone=z,
                action=a,
                screened=6,
                fresh=4,
                paired=3,
                selected=tags.count(i),
            )
            for i, (z, a) in enumerate(c.names(), 1)
        ],
    )
    obs = np.array([2, 3, 0, 2, 5])
    scores, both = c.join(doc, obs)
    assert sum(v["selected"] for v in scores) == 5
    assert both["all"]["proposed_blocks"] == 1
    assert (
        both["EC"]["changed"]["gained"] == 1
        and both["outside"]["changed"]["unclear"] == 1
    )
    with pytest.raises(ValueError):
        c.join(doc, obs[:-1])
    doc["sample"][0]["suggested"] = 0
    with pytest.raises(ValueError):
        c.join(doc, obs)
    doc["sample"][0]["suggested"] = 2
    doc["groups"][1]["selected"] = 0
    with pytest.raises(ValueError):
        c.join(doc, obs)
