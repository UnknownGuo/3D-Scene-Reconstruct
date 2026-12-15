import pytest
import numpy as np

from scratch.m3.qa import portable_replay as pr


def record():
    return dict(
        band=1.35,
        second=1,
        tx=[1, 2, 3],
        rx=[4, 5, 6],
        support=7,
        positive=1,
        valid=1,
        outage=False,
        los=False,
        gain=1e-8,
        pl_db=80,
        ds_ns=0,
        mean_delay_ns=12,
        paths=[
            dict(
                gain=1e-8, delay_ns=12, hits=[dict(layer="roof", primitive=0, face=17)]
            )
        ],
    )


def outage():
    return dict(
        record(),
        positive=0,
        valid=0,
        outage=True,
        gain=0,
        pl_db=None,
        ds_ns=None,
        mean_delay_ns=None,
        paths=[],
    )


def test_interaction_bound_to_correct_layer_and_triangle():
    row = record()
    link = {k: row[k] for k in pr.KEYS}
    assert pr.associate(link, row, {"roof": np.array([17])}) == {"roof": 1}
    for ids in ({}, {"roof": [11]}, {"wall": [17]}, {"roof": []}):
        with pytest.raises(ValueError, match="interaction"):
            pr.associate(link, row, ids)


@pytest.mark.parametrize(
    "bad",
    [
        dict(second=2),
        dict(tx=[1, 2, 4]),
        dict(positive=0),
        dict(pl_db=10),
        dict(gain=-1),
    ],
)
def test_omit_foreign_or_nonphysical_result(bad):
    with pytest.raises(ValueError, match="wrong link"):
        pr.associate(record(), dict(record(), **bad), {"roof": [17]})


def test_compare_preserves_outage_and_tiny_changes():
    ref = record()
    assert pr.compare(ref, record())["identical"]
    tiny = pr.compare(ref, dict(record(), mean_delay_ns=12.000000000001))
    assert tiny["consistent"] and not tiny["identical"]
    assert not pr.compare(ref, dict(record(), gain=1e-12))["consistent"]
    assert not pr.compare(ref, outage())["consistent"]
    assert pr.compare(outage(), outage())["consistent"]
    new = record()
    new["paths"][0]["hits"][0]["face"] = 16
    assert not pr.compare(ref, new)["consistent"]


def test_failed_link_still_in_denominator():
    cases = [
        dict(
            rows=[r],
            source=dict(sha256="hash"),
            seed=i,
            params={"samples_per_src": 19},
            interactions={"roof": int(not r["outage"])},
        )
        for i, r in enumerate([record(), outage(), outage()])
    ]
    res = pr.summarize(cases)
    assert [res[k] for k in ["trials", "affected", "outages"]] == [3, 1, 2]
    assert res["links"][0]["loss_db"] == [80, None, None]
    cases[2]["rows"][0]["band"] = 3.2
    with pytest.raises(ValueError, match="order"):
        pr.summarize(cases)
