import numpy as np
from scratch.m4.building.survey import order, edges, cycle, seam_plan


def split_octahedron():
    v = np.array(
        [
            [1.0, 0, 0],
            [0, 1, 0],
            [-1, 0, 0],
            [0, -1, 0],
            [0, 0, 1],
            [0, 0, 1],
            [0, 0, -1],
        ]
    )
    f = np.array(
        [
            [0, 1, 4],
            [1, 2, 4],
            [2, 3, 5],
            [3, 0, 5],
            [1, 0, 6],
            [2, 1, 6],
            [3, 2, 6],
            [0, 3, 6],
        ]
    )
    return v, f


def test_seam_repair_requires_no_coordinate_change_and_preserves_context():
    v, f = split_octahedron()
    body = np.arange(len(f)) < 4
    remap, before, after, items = seam_plan(v, f, body)
    assert before["open"] == 4 and after["open"] == 0
    assert before["shared"] == after["shared"] == 4
    assert after["nonmanifold"] == after["winding"] == 0
    assert items == [dict(keep=4, drop=5, closed=4)]
    np.testing.assert_array_equal(v[remap[f]], v[f])


def test_nearby_real_edges_are_never_snapped():
    v, f = split_octahedron()
    v[5, 0] = 1e-10
    remap, before, after, items = seam_plan(v, f, np.ones(len(f), bool))
    assert not items and after == before
    np.testing.assert_array_equal(remap, np.arange(len(v)))
    assert edges(f, np.arange(8) == 0)[0]["open"] == 1


def test_bow_ties_and_opposed_components_are_rejected():
    assert not cycle(
        np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [0, 4, 5], [0, 5, 6], [0, 6, 4]]), 0
    )
    v, f = split_octahedron()
    f[0] = f[0, ::-1]
    assert not seam_plan(v, f, np.ones(len(f), bool))[3]


def test_building_priority_excludes_incomplete_or_rejected_objects():
    def item(i, ok=True, sensitive=True, complete=True):
        return dict(
            building=i,
            gate="accepted" if ok else "bad",
            wall_m2=100 * i,
            radio=[dict(complete=complete, glass_sensitive=sensitive)],
        )

    data = dict(
        candidates=[
            item(5, False),
            item(12, complete=False),
            item(1),
            item(8, sensitive=False),
            item(3),
        ]
    )
    assert [x["building"] for x in order(data)] == [3, 1]
    assert len(order(data, False)) == 4
