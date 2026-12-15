import hashlib

import numpy as np
import pytest

from scratch.m3.rf.solve import bound_files, power_metrics, verify_link


def test_direct_path_not_shortest_bent_path():
    evt = np.zeros((3, 1, 1, 4), int)
    evt[0, 0, 0] = [4, 8, 0, 0]
    row, p = power_metrics(
        [1.0, 1.0, 0.0, 99.0],
        [0.0, 0.0, 0.0, 0.0],
        np.array([1.0, 3.0, 1.0, -1.0]) * 1e-9,
        [True, True, True, False],
        evt,
    )
    assert row["valid"] == 3 and row["positive"] == 2 and not row["los"]
    assert row["mean_delay_ns"] == pytest.approx(2) and row["ds_ns"] == pytest.approx(1)
    assert row["pl_db"] == pytest.approx(-10 * np.log10(2))
    assert p.tolist() == [1.0, 1.0, 0.0, 0.0]
    direct, _ = power_metrics([0.25], [0.5], [1e-8], [True], np.zeros((3, 1, 1, 1)))
    assert direct["los"] and direct["direct_gain"] == direct["gain"]


def test_no_path_is_missing_not_zero_db():
    row, _ = power_metrics([], [], [], [], np.zeros((3, 0)))
    assert row["outage"] and row["ds_ns"] is None and row["pl_db"] is None
    with pytest.raises(ValueError, match="nonphysical"):
        power_metrics([1.0], [0.0], [-1.0], [True], np.array([[1]]))
    with pytest.raises(ValueError, match="inconsistent"):
        power_metrics([1.0], [0.0], [1e-9], [True], np.zeros((3, 2)))


def test_refuse_shifted_or_non_development_endpoint():
    p = dict(band=1.35, second=53, tx=[1.0, 2.0, 3.0], rx=[0.0, 0.0, -5.0])
    src = {
        (1.35, 53): dict(
            split="development",
            clipped="False",
            valid_sec="True",
            rt_eligible="True",
            tx_rx_segment_in_E_geometry="True",
            **{
                f"{k}_{axis}_m": str(v)
                for k in ("tx", "rx")
                for axis, v in zip("xyz", p[k])
            },
        )
    }
    assert verify_link(p, src, "development") == (1.35, 53)
    with pytest.raises(ValueError):
        verify_link(dict(p, rx=[0.0, 0.0, -4.9999999]), src, "development")
    with pytest.raises(ValueError):
        verify_link(p, src, "frozen_test")


def test_bound_assets_cannot_change(tmp_path):
    p = tmp_path / "mesh.ply"
    p.write_bytes(b"base")
    h = hashlib.sha256(b"base").hexdigest()
    info = dict(
        scenarios={"one": dict(path=p.name, sha256=h, objects={"a": {"layer": "m"}})},
        registry={"m": dict(file=p.name, sha256=h)},
    )
    assert bound_files(tmp_path, info, ["one"]) == {p.name: h}
    p.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        bound_files(tmp_path, info, ["one"])
