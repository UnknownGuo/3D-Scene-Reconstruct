import copy
import pytest
from scratch.m3.qa import area_review as ar


def test_keeps_inconclusive_and_missing_in_the_original_denominator():
    cases = [
        (8, 0, -1, None, None),
        (0, 0, 0, [1, 0, 1, 1], None),
        (4, 1, 1, [3, 1, 2, 2], "e"),
        (0, 0, 2, [2, 0, 2, 2], "3"),
        (1, 2, 3, [4, 1, 3, 3], "2"),
        (7, 1, 4, [3, 0, 3, 2], "7"),
    ]
    rows = []
    for (p, e, n, c, a), want in zip(cases, ar.OUTCOMES, strict=True):
        verdict, reason = ar.judge(p, e, n, c, a)
        assert verdict == want
        rows.append(
            dict(predicted=p, evidence=e, photo=a, reason=reason, verdict=verdict)
        )
    total = dict(draws=6, missing=1, no_pair=1, paired=4)
    x = ar.tabulate(rows, total)
    assert x["readable"] == 3
    assert x["by_evidence"]["inferred"]["disagree"] == 1
    assert x["readable_prediction_by_photo"][0][2] == 1
    assert x["readable_prediction_by_photo"][1][1] == 1
    assert x["readable_prediction_by_photo"][7][6] == 1
    assert x["unclear_reason"]["edge"] == 1
    assert sum(x[k] for k in ar.OUTCOMES) == 6
    with pytest.raises(ValueError):
        ar.tabulate(rows[1:], total)


@pytest.mark.parametrize(
    "counts,want",
    [
        ([1, 0, 1, 0], "field_of_view"),
        ([2, 1, 1, 1], "same_face"),
        ([4, 1, 3, 1], "quality"),
        ([5, 1, 4, 3], "separation"),
    ],
)
def test_first_unmet_requirement(counts, want):
    assert ar.judge(3, 1, 0, counts, None) == ("no_pair", want)


@pytest.mark.parametrize(
    "args",
    [
        (8, 0, 0, [0, 0, 0, 0], None),
        (0, 0, -1, None, None),
        (2, 0, 1, [2, 0, 2, 2], "2"),
        (0, 2, 1, [2, 0, 2, 2], "1"),
        (2, 1, 0, [2, 0, 2, 2], "1"),
        (1, 1, 3, [5, 2, 4, 2], "3"),
        (1, 1, 1, [3, 0, 1, 1], "2"),
        (1, 2, 1, [2, 0, 2, 2], "0"),
    ],
)
def test_contradictory_join_rejected(args):
    with pytest.raises(ValueError):
        ar.judge(*args)


def test_coded_record_is_bound_to_the_exact_sheets():
    data = ar.load_json(ar.HERE / "area_readings.json")
    sample = ar.load_json(ar.SAMPLE)
    assert data["sample"] == ar.digest(ar.SAMPLE)
    assert (
        ar.digest(ar.HERE / "area_readings.json")
        == "aaecdc1714b4f179b67b1ac5ccbd871b59c7b6bb4425079055135ec895a3f544"
    )
    assert sample["cohort"] == "val" and sample["n_views"] == 136
    assert sample["code"] == ar.digest(ar.HERE / "area_sample.py")
    n = sum(x["paired"] for x in sample["totals"].values())
    assert len(ar.decode(data, n)) == 222
    bad = copy.deepcopy(data)
    bad["entries"][-1] = "???"
    with pytest.raises(ValueError):
        ar.decode(bad, n)
    with pytest.raises(ValueError):
        ar.decode(data, n - 1)
