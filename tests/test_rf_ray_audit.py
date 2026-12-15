from types import SimpleNamespace
import numpy as np
import pytest
from scratch.m3.rf.ray_audit import (
    check_faces,
    object_fractions,
    rank,
    independent,
    repeated,
)


def test_distinct_seeds_same_design():
    plan = dict.fromkeys(
        ["links", "flights", "support", "scene", "code", "sionna", "keep"], 1
    )
    plan.update(
        seeds=[1, 2],
        phase="M3_development",
        parameters={"samples_per_src": 100, "max_num_paths_per_src": 50, "los": True},
    )
    high = dict(
        plan, seeds=[3, 4], parameters=dict(plan["parameters"], samples_per_src=200)
    )
    independent([plan, high])
    for altered in (
        plan,
        dict(high, scene="abc"),
        dict(high, parameters=dict(high["parameters"], los=False)),
        dict(high, parameters=dict(high["parameters"], max_num_paths_per_src=40)),
    ):
        with pytest.raises(ValueError):
            independent([plan, altered])


def test_reflections_attached_to_face():
    s = SimpleNamespace(v=np.eye(3), f=np.array([[0, 1, 2]]))
    hit = dict(face=0, xyz_m=[0.0, 0.0, 1.0], layer="roof")
    args = s, np.zeros(1, int), ["roof"]
    assert check_faces([hit], *args)["n"] == 1
    for wrong in (
        dict(hit, face=-1),
        dict(hit, layer="tree"),
        dict(hit, xyz_m=[0, 0, 1.2]),
    ):
        with pytest.raises(ValueError):
            check_faces([wrong], *args)


def test_path_share_is_not_double_counted_and_crossings_are_not_causal():
    ids = np.array([1, 1, 3, 0])
    row = dict(
        gain=1, paths=[dict(gain=0.6, hits=[dict(face=i) for i in [0, 1, 2, 3, None]])]
    )
    assert object_fractions(row, ids) == {1: 0.6, 3: 0.6}
    links = [dict(band=4.9, second=1, support=401)]
    rec = [dict(crossings=[dict(building=3, layer="facade")] * 2, robust={"glass": 4})]
    data = [dict(baseline=[[row, dict(gain=0, paths=[])]])]
    ranked = rank(links, rec, data, ids)
    assert ranked[0]["building"] == 3 and ranked[0]["supported_glass"] == 1
    assert ranked[0]["majority_supported"] == 0 and ranked[1]["supported_glass"] == 0
    assert (
        rank([dict(links[0], support=400)], rec, data, ids)[0]["supported_glass"] == 0
    )


def test_confirmatory_failure_cannot_be_pooled_away():
    def group(v):
        return [[dict(pl_db=a, ds_ns=1, los=False, outage=a is None) for a in v]]

    rec = [dict(band=3.2, second=1)]
    runs = [(group([100, 101]), group([95, 96])), (group([90, 91]), group([82, 84]))]
    assert not repeated(rec, runs)[0]["robust_3db"]
    runs[1] = (group([99, 100]), group([88, 89]))
    assert repeated(rec, runs)[0]["robust_3db"]


def test_reject_unregistered_scene(tmp_path):
    from scratch.m3.qa.body_audit import run as bodies
    from scratch.m3.rf.ray_audit import run

    for key in ["rf0", "../rf1", ""]:
        with pytest.raises(ValueError, match="unrecognized RF variant"):
            run(tmp_path, tmp_path, tmp_path, tmp_path, variant=key)
        with pytest.raises(ValueError, match="unrecognized RF variant"):
            bodies(tmp_path, tmp_path, tmp_path, variant=key)
