import json
import numpy as np
import pytest
from scratch.m3.qa import landmark_check as q


def test_region_axes_follow_both_selection_scripts(tmp_path, monkeypatch):
    grid = dict(x0=0.0, y0=0.0, step=1.0, nx=6, ny=4)
    e = np.ones((4, 6), bool)
    c = e.copy()
    c[:, :2] = False
    monkeypatch.setattr(
        q, "grid_data", lambda path: (grid, dict(E=e, C=c, EC=c, outside=~c))
    )
    l1 = tmp_path / "l1.json"
    sel = tmp_path / "sel.json"
    l1.write_text(json.dumps({"L1": {"bbox": [0, 2, 2, 5]}}))
    sel.write_text(json.dumps({"bbox_colmap_xyxy": [2, 1, 4, 3]}))
    mat = np.eye(4)
    mat[0, 3] = 1
    mat[1, 3] = -1
    x = np.array([[2.0, 1.0, 0.0], [4.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    m = q.regions(x, mat, tmp_path, l1, sel)
    assert m["L1"].tolist() == [True, False, False]
    assert m["L2"].tolist() == [False, True, False]
    box = tmp_path / "declared.json"
    box.write_text(json.dumps({"C": [[0, 0, 0], [3, 3, 3]]}))
    with pytest.raises(ValueError, match="ROI"):
        q.regions(x, mat, tmp_path, l1, sel, box)


def test_misses_are_not_perfect_matches():
    s = {
        "distance": np.array([0.0, 0.2, 3.0]),
        "signed_hit_m": np.array([0.0, np.inf, -2.0, 2.0, 0.05]),
    }
    a = {"track": np.array([0, 1, 1, 1, 2]), "cycle": np.array([True, False, False])}
    r = q.measurements(s, a, np.array([True, True, False]))
    assert r["rays"] == 4 and r["misses"] == 1 and r["first_abs_m"]["n"] == 3
    assert r["first_early_1m"] == r["first_late_1m"] == r["first_good_0p3m"] == 1
    assert r["points"]["n"] == 2 and r["cycles"] == 1
    z = q.measurements(s, a, np.zeros(3, bool))
    assert z["points"] == {"n": 0} and z["first_abs_m"] == {"n": 0}


def test_l2_real_serialized_extent(tmp_path, monkeypatch):
    import ast
    from pathlib import Path
    from scratch.m3 import frames

    # Check against the writer itself, including its xyxy reordering.
    tree = ast.parse(Path(frames.__file__).read_text())
    raw = next(
        ast.literal_eval(n.value)
        for n in ast.walk(tree)
        if isinstance(n, ast.Assign)
        and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id == "bbox"
    )
    assert raw == [-305.0, -185.0, 10.0, 140.0]
    l2 = raw[::2] + raw[1::2]
    grid = dict(x0=-400.0, y0=-400.0, step=10.0, nx=80, ny=80)
    e = np.ones((80, 80), bool)
    monkeypatch.setattr(
        q, "grid_data", lambda path: (grid, dict(E=e, C=e, EC=e, outside=~e))
    )
    region = tmp_path / "r.json"
    region.write_text(
        json.dumps(
            {"L1": {"bbox": [37.0, 155.5, 122.0, 255.5]}, "bbox_colmap_xyxy": l2}
        )
    )
    pts = np.array(
        [
            [-305.0, 10.0, 0.0],
            [-185.1, 139.99, 0.0],
            [-260.0, -50.0, 0.0],
            [-100.0, 60.0, 0.0],
            [-185.0, 100.0, 0.0],
            [80.0, 155.0, 0.0],
            [80.0, 215.0, 0.0],
        ]
    )
    zones = q.regions(pts, np.eye(4), None, region, region)
    assert zones["L2"].tolist() == [True, True, False, False, False, False, False]
    assert zones["L1"].tolist() == [False, False, False, False, False, True, True]
