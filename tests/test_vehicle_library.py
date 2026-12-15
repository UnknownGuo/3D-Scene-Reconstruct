from pathlib import Path
import pytest
import numpy as np
from scratch.m3.rf.solve import load_json
from scratch.m4.vehicle import library as lib

OPT = load_json(Path(__file__).resolve().parents[1] / "scratch/m4/vehicle/library.json")


def test_vehicle_types_are_different_and_coach_stands():
    q = OPT["choices"]
    assert q["flatbed"]["source"] != q["box_truck"]["source"]
    assert q["van"]["dimensions_m"] != q["mpv"]["dimensions_m"]
    (v, f, c, names), raw = lib.compile_asset(q["bus"], None)
    assert raw is None and len(f) > 200
    dims = q["bus"]["dimensions_m"]
    pts = lib.verify(v, f, c, names, dims)
    assert pts.shape == (4, 3)
    np.testing.assert_allclose(pts[:, 2], 0, atol=0.00001)
    with pytest.raises(ValueError):
        lib.verify(v + [0, 0, 0.25], f, c, names, dims)
    with pytest.raises(ValueError, match="degenerate"):
        lib.verify(v, np.vstack([f, [0, 1, 1]]), c, names, dims)
    damaged = v.copy()
    damaged[np.char.startswith(names, "wheel"), 0] *= 0.92
    with pytest.raises(ValueError, match="elliptical"):
        lib.verify(damaged, f, c, names, dims)
    with pytest.raises(ValueError):
        lib.verify(v, f, c, np.array(["body"] * len(names)), dims)


def test_no_asset_ingestion_outside_registered_license(tmp_path):
    (tmp_path / "License.txt").write_text("not verified")
    with pytest.raises(ValueError, match="license"):
        lib.run(
            tmp_path,
            Path(__file__).resolve().parents[1] / "scratch/m4/vehicle/library.json",
            tmp_path / "new",
        )
    with pytest.raises(ValueError):
        lib.compile_asset({"source": "../../../external"}, tmp_path)
