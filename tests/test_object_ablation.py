"""Two-link development-only RF2 sensitivity: source identity and pairing."""

import numpy as np
import pytest


def test_facade_partition_uses_original_ids_not_local_primitive_or_all_core_faces():
    from scratch.m3.rf import object_ablation as obj

    claims = np.array([49, 43, 12, 49, 43, 0, 49, 13])
    ids = np.array([2, 3, 4, 5, 6, 7])
    groups = obj.partition(ids, claims)
    assert {k: ids[v].tolist() for k, v in groups.items()} == {
        "other_facade": [2, 5, 7],
        "C49": [3, 6],
        "C43": [4],
    }
    for bad in ([2, 3, 4, 4], [2, 4, 3], [-1, 3, 4], [2, 3, 4, 8], [2, 3]):
        with pytest.raises(ValueError):
            obj.partition(np.array(bad), claims)


def test_emit_same_mesh_and_exactly_one_itu_change(tmp_path):
    from scratch.m3.rf import layers, object_ablation as obj, solve
    from scratch.m3.qa.portable_scene import read_ply

    (tmp_path / "meshes").mkdir()
    mat = {k: dict(itu=k, thickness_m=0.35) for k in ("concrete", "glass")}
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype="f")
    f = np.array([[0, 1, 2], [2, 1, 3], [0, 3, 1], [0, 2, 3]])
    reg = {
        "building": layers.publish(tmp_path, "building", v[:3], f[:1], np.array([0])),
        "facade": layers.publish(tmp_path, "facade", v, f[1:], np.array([1, 2, 3])),
    }
    plan = {k: dict(layer=k, material="concrete") for k in reg}
    base = layers.write_xml(tmp_path / "baseline.xml", reg, mat, plan)
    scene = dict(registry=reg, scenarios=dict(baseline=base))
    claims = np.array([49, 49, 0, 43])
    obj.split_scene(tmp_path, scene, mat, claims)
    cases = scene["scenarios"]
    assert set(cases) == {"baseline", "split", "glass_C49", "glass_C43"}
    assert cases["baseline"]["objects"] == plan
    solve.bound_files(tmp_path, scene, list(cases))
    for kind, target in [("split", None), ("glass_C49", "C49"), ("glass_C43", "C43")]:
        case = cases[kind]
        assert case["faces"] == 4
        found = {}
        for name, spec in case["objects"].items():
            rec = scene["registry"][spec["layer"]]
            xyz, tri, _ = read_ply(
                tmp_path / rec["file"], rec["vertices"], rec["faces"], False
            )
            ids = np.load(tmp_path / rec["indices"])
            np.testing.assert_array_equal(xyz[tri], v[f[ids]])
            assert case["materials"]["slot_" + name]["thickness_m"] == 0.35
            found[name] = ids.tolist()
        assert found == {"building": [0], "C49": [1], "other_facade": [2], "C43": [3]}
        xml = (tmp_path / case["path"]).read_text()
        assert xml.count('value="glass"') == int(target is not None)
        assert (
            xml.replace('value="glass"', 'value="concrete"')
            == (tmp_path / "split.xml").read_text()
        )
        if target:
            assert case["materials"]["slot_" + target]["itu"] == "glass"


def test_only_frozen_links_and_verified_facade_crossings():
    from scratch.m3.rf import object_ablation as obj

    links = [
        dict(band=b, second=s, support=401, tx=[1, 2, 3], rx=[4, 5, 6])
        for b, s in [(4.9, 205), (3.2, 479), (3.2, 480)]
    ]
    rays = [dict(x, crossings=[]) for x in links]
    rays[2]["crossings"] = [
        dict(layer="facade", building=None, face=i) for i in [9885915, 9947290]
    ]
    rays[0]["crossings"] = [
        dict(layer="facade", building=32, face=i) for i in [9474211, 9673825]
    ]
    faces = {"C49": np.array([9885915, 9947290]), "C43": np.array([9474211, 9673825])}
    assert obj.anchors(links, rays, faces) == [2, 0]
    with pytest.raises(ValueError):
        obj.anchors(links, rays, dict(faces, C49=faces["C43"]))
    with pytest.raises(ValueError):
        obj.anchors(links, [dict(rays[0], rx=[4, 5, 7]), *rays[1:]], faces)
    rays[2]["crossings"][0]["building"] = 49
    with pytest.raises(ValueError):
        obj.anchors(links, rays, faces)


def _row(pl, mean, *, face=12):
    outage = pl is None
    gain = 0 if outage else 10 ** (-pl / 10)
    path = dict(gain=gain, delay_ns=mean, hits=[dict(event=4, face=face)])
    return dict(
        band=3.2,
        second=480,
        support=401,
        tx=[0, 0, 0],
        rx=[0, 0, 1],
        positive=int(not outage),
        valid=int(not outage),
        los=False,
        gain=gain,
        pl_db=pl,
        mean_delay_ns=mean,
        ds_ns=None if outage else 0,
        outage=outage,
        paths=[] if outage else [path],
    )


def test_paired_report_keeps_split_drift_separate_and_outages_null():
    from scratch.m3.rf import object_ablation as obj

    trials = [
        dict(
            seed=i,
            archive=_row(100, 5),
            baseline=_row(100, 5),
            split=_row(99, 5),
            glass_C49=_row(89, 3),
            glass_C43=_row(99, 5),
        )
        for i in [42, 43, 44, 60, 61, 62]
    ]
    trials[1]["glass_C43"] = _row(None, None)
    trials[2]["glass_C49"] = _row(89, 3, face=13)
    report = obj.compare_trials(trials)
    checks = report["pooled"]
    assert checks["baseline_to_split"]["pl_db"]["paired_median"] == -1
    assert checks["split_to_glass_C49"]["pl_db"]["paired_median"] == -10
    assert checks["split_to_glass_C49"]["mean_delay_ns"]["paired_median"] == -2
    assert checks["split_to_glass_C49"]["robust_3db"]
    assert checks["split_to_glass_C43"]["outage_b"] == 1
    assert checks["split_to_glass_C43"]["pl_db"]["n"] == 5
    assert not checks["split_to_glass_C43"]["robust_3db"]
    assert report["pairs"][1]["split_to_glass_C43"]["pl_db"] is None
    assert report["pairs"][2]["split_to_glass_C49"]["same_source_paths"] is False
    assert report["pairs"][0]["split_to_glass_C49"]["same_source_paths"] is True
    trials[2]["glass_C49"]["second"] += 1
    with pytest.raises(ValueError):
        obj.compare_trials(trials)


def test_run_refuses_overwrite_or_writes_under_source(tmp_path):
    from scratch.m3.rf import object_ablation as obj

    source = tmp_path / "root"
    source.mkdir()
    with pytest.raises(FileExistsError):
        obj.run(source, tmp_path / "flights", tmp_path)
    with pytest.raises(ValueError):
        obj.run(source, tmp_path / "flights", source / "result")
    assert not list(source.iterdir())
