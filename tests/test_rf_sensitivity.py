import pytest
from scratch.m3.rf.sensitivity import contrast, link_stats, stats, read
from scratch.m3.rf.solve import publish
from scratch.m3.train_workspace import digest


def trial(pl, los=False):
    return dict(
        band=1.35,
        second=10,
        support=401,
        pl_db=pl,
        gain=0 if pl is None else 10 ** (-pl / 10),
        los=los,
        outage=pl is None,
        ds_ns=None if pl is None else 10.0,
    )


def test_overlapping_seed_ranges_do_not_rank_as_reliable():
    left = [trial(90), trial(100)]
    right = [trial(94), trial(104)]
    d = link_stats(left[0], left, right)
    assert d["pl_db"]["paired_median"] == 4 and not d["robust_3db"]
    d = link_stats(left[0], left, [trial(78, True), trial(80, True)])
    assert d["robust_3db"] and d["flip"] and not d["unstable_los"]
    assert d["pl_db"]["paired_median"] == -16.0
    with pytest.raises(ValueError):
        contrast([1], [2])
    with pytest.raises(ValueError):
        contrast([1, 2], [2])


def test_outages_stay_in_denominator_not_zero_power_error():
    left = [trial(90), trial(91)]
    right = [trial(None), trial(77, True)]
    d = link_stats(left[0], left, right)
    s = stats([d])
    assert d["pl_db"]["paired_median"] == -14 and d["unstable_los"] and not d["flip"]
    assert (
        not d["robust_3db"]
        and s["pl_db"]["n"] == 0
        and s["ds_ns"]["abs_paired_median"] is None
    )
    assert s["outage_b"] == 1 and s["links"] == 1
    assert contrast([None, None], [1, 2])["paired_median"] is None


def test_solver_receipts_and_order(tmp_path):
    plan = tmp_path / "binding.json"
    publish(
        plan,
        dict(cases=["a"], seeds=[1], links=[dict(band=1.35, second=10, support=401)]),
    )
    sha = digest(plan)

    def fixture(t):
        file = tmp_path / "a_1.json"
        publish(file, dict(key="a", binding=sha, seed=1, rows=[t]))
        rec = dict(file=file.name, binding=sha, sha256=digest(file))
        publish(file.with_suffix(".receipt"), rec)
        publish(tmp_path / "complete.json", dict(binding=sha, receipts=[rec]))

    fixture(trial(81))
    assert read(tmp_path)[1]["a"][0][0]["pl_db"] == 81
    (tmp_path / "a_1.receipt").write_text("{}")
    with pytest.raises(ValueError, match="solver file"):
        read(tmp_path)
    fixture(dict(trial(81), second=11))
    with pytest.raises(ValueError, match="mispaired"):
        read(tmp_path)
    fixture(dict(trial(81), gain=4.0))
    with pytest.raises(ValueError, match="inconsistent"):
        read(tmp_path)
