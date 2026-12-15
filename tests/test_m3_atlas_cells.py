import numpy as np
import pytest

from scratch.m3.qa import atlas_cells as ac


def samples():
    return [
        np.array(v, dtype="i4")
        for v in [
            [[0, 0, 0, 0], [0, 1, 3, 0], [0, 7, 5, 0], [0, 0, 0, 0]],
            [[8] * 4, [8, 8, 0, 8], [8, 7, 1, 8], [8] * 4],
            [[0] * 4, [0] * 4, [0, 1, 2, 0], [0] * 4],
            [[0] * 4, [0] * 4, [0, 396, 53, 0], [0] * 4],
        ]
    ]


def test_empty_unknown_and_candidate_are_distinct():
    data = samples()
    cells, box = ac.pack(*data)
    assert box == [1, 1, 2, 2]
    assert cells.dtype.str == "<u2"
    valid, core, lab, ev, own = ac.unpack(cells)
    assert valid.all()
    assert core.tolist() == [[True, False], [False, True]]
    assert lab.tolist() == [[7, 1], [8, 0]]
    assert ev.tolist() == [[1, 2], [0, 0]]
    assert own.tolist() == [[396, 53], [0, 0]]
    assert int(cells[1, 0]) == 9 and int(cells[1, 1]) == 65
    data[0][1, 1] = 0
    assert ac.pack(*data)[0][1, 0] == 0


@pytest.mark.parametrize("field,wrong", [(0, 8), (1, 9), (2, 3), (3, 512), (3, -2)])
def test_reject_contaminated_or_unencodable_cells(field, wrong):
    t = samples()
    t[field][2, 1] = wrong
    with pytest.raises(ValueError, match="invalid top"):
        ac.pack(*t)


def test_never_claim_a_roof_in_an_empty_cell():
    t = samples()
    t[3][1, 1] = 12
    with pytest.raises(ValueError, match="invalid top"):
        ac.pack(*t)
    with pytest.raises(ValueError, match="encoding"):
        ac.unpack(np.array([0, 9 + 128], "<u2"))


def test_candidate_without_top_hit_remains_listed():
    data = samples()
    data[3][2, 1:3] = 1
    a, _ = ac.pack(*data)
    v = dict(label=7, code="V001", faces=1, inferred=0, observed=1)
    rows = [
        dict(label=1, code="C01", faces=5, observed=2, inferred=3),
        v,
        dict(v, code="V002"),
    ]
    tower = [dict(id="C01", n=1, core=0)]
    info = ac.object_tops(a, rows, tower)
    assert [k["cells"] for k in info] == [1, 1, 0]
    assert [k["observed"] for k in info] == [0, 1, 0]
    with pytest.raises(ValueError, match="disagreement"):
        ac.object_tops(a, rows, [dict(tower[0], n=3)])
