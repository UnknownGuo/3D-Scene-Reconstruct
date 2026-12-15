import pytest
import numpy as np
from scratch.m3.qa import ground_validation as v


def test_partition_recovers_both_policies():
    ids, tags = v.partition(np.array([1, 3, 7]), np.array([2, 3, 7]))
    assert ids.tolist() == [1, 2, 3, 7]
    assert tags.tolist() == [3, 2, 1, 1]
    for bad in ([4, 1], [1, 1], [-1, 7], [1.1, 3.3], [], [[1, 3]]):
        with pytest.raises(ValueError):
            v.partition(np.asarray(bad), ids)
        with pytest.raises(ValueError):
            v.partition(ids, np.asarray(bad))


def sample():
    return {
        "sample": [dict(group=i, ordinal=i) for i in range(1, 7)],
        "counts": [
            dict(
                id=i,
                zone="EC" if i <= 3 else "outside",
                group=["retained", "added", "withdrawn"][(i - 1) % 3],
                size=4,
                available=3,
                paired=2,
                selected=1,
            )
            for i in range(1, 7)
        ],
    }


def test_compare_keeps_conditional_denominators():
    counts, results = v.compare(sample(), np.array([2, 2, 5, 0, 3, 2]))
    assert counts[3]["photo"] == [1, 0, 0, 0, 0, 0, 0, 0]
    w = results["E"]["whole"]
    c = results["E"]["centres"]
    assert (w["changed"], w["gained"], w["lost"], w["unclear"], w["still_wrong"]) == (
        4,
        2,
        0,
        1,
        1,
    )
    assert (c["changed"], c["gained"], c["lost"], c["unclear"]) == (4, 2, 1, 1)
    assert w["still_soil_but_paved"] == 1
    assert results["EC"]["whole"]["gained"] == 2
    assert results["outside"]["whole"]["gained"] == 0
    for method in ("whole", "centres"):
        for key in (
            "changed",
            "gained",
            "lost",
            "still_wrong",
            "n",
            "comparable",
            "unclear",
        ):
            assert results["E"][method][key] == sum(
                results[region][method][key] for region in ("EC", "outside")
            )


def test_compare_rejects_misaligned_photos():
    obs = np.arange(6)
    for k, field, bad in (
        ("sample", "group", 5),
        ("sample", "ordinal", 2),
        ("counts", "group", "withdrawn"),
        ("counts", "selected", 0),
        ("counts", "paired", 5),
        ("counts", "zone", "outside"),
    ):
        d = sample()
        d[k][0][field] = bad
        with pytest.raises(ValueError):
            v.compare(d, obs)
    with pytest.raises(ValueError):
        v.compare(sample(), obs[:-1])
