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
    sel.write_text(json.dumps({"bbox_colmap_xyxy": [2, 4, 1, 3]}))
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
