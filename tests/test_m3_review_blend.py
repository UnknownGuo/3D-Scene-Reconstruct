"""Review objects remain linked to source candidates, with no new IDs."""

import pytest
import numpy as np
from scratch.m3.qa import review_blend as rv


def cases():
    q = dict(
        label_id=np.array([0, 1, 1, 1, 1, 1, 1, 3]),
        building_instance_id=np.array([0, 1, 0, 0, 2, 0, 0, 0]),
    )
    idx = np.array([0, 1, 2, 2, 3, 4, 0, 0], np.int32)
    cat = []
    bounds = []
    rows = []
    for i, (b, flag, ec, outer) in enumerate(
        (
            (1, "unchanged", 1, 1),
            (None, "building_review", 1, 0),
            (2, "canopy_conflict", 0, 2),
            (None, "unchanged", 0, 3),
        ),
        1,
    ):
        count = int(np.sum(idx == i))
        cat.append(
            dict(
                core=i,
                building=b,
                faces=count,
                gate="accepted" if b else "reject:area",
                height_p98_m=4,
            )
        )
        bounds.append(
            dict(
                candidate=i, official=b, top_m2=dict(E=ec + outer, EC=ec, outside=outer)
            )
        )
        rows.append(dict(core=i, official=b, all_faces=[count, 0, 0, 0, 0], trial=flag))
    return (
        q,
        idx,
        cat,
        dict(candidates={"both": [1]}, profiles=bounds),
        dict(rows=rows, without_core=[1, 0, 0, 0, 0], review=[2], flagged=[3]),
    )


def test_subset_selection_never_promotes_or_drops_ids():
    rows = rv.index_cases(*cases())
    assert rv.subsets(rows) == {
        rv.CORE: [1, 2],
        rv.WATCH: [2, 3],
        rv.ALL: [1, 2, 3, 4, 0],
    }
    assert [r["original"] for r in rows.values()] == [1, 0, 2, 0, 0]
    assert sum(r["faces"] for r in rows.values()) == 6
    assert rows[1]["crosses"] and not rows[2]["crosses"]
    assert rows[3]["watch"] and not rows[4]["watch"]
    assert rows[0]["original"] == 0 and rows[0]["folder"] == 4


@pytest.mark.parametrize(
    "failure", ["foreign", "owner", "missing", "assignment", "zero", "region", "watch"]
)
def test_check_bad_membership(failure):
    q, idx, c, area, trial = cases()
    if failure == "foreign":
        idx[0] = 2
    if failure == "owner":
        q["building_instance_id"][2] = 2
    if failure == "missing":
        c.pop()
    if failure == "assignment":
        trial["rows"][1]["official"] = 3
    if failure == "zero":
        trial["without_core"][0] = 0
    if failure == "region":
        area["profiles"][0]["top_m2"]["EC"] = 2
    if failure == "watch":
        trial["review"] = []
    with pytest.raises(ValueError):
        rv.index_cases(q, idx, c, area, trial)
