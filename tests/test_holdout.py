import json
import subprocess
import sys
import numpy as np
import pytest

from scratch.m4.holdout import cast_grid, matrix, require_bound, summarize
from scratch.m3.refine.geometry import scene
from scratch.m3.train_workspace import digest


def test_no_reference_and_no_prediction_are_different():
    ref = np.array([1, 0, 3, 7, 0, 3], dtype="u1")
    lab = np.array([1, 1, 0, 3, 0, 3], dtype="u1")
    ev = np.array([1, 1, 0, 2, 0, 2], dtype="u1")
    score = summarize(matrix(ref, lab, ev))
    assert (score["agreement"], score["disagreement"], score["abstention"]) == (2, 1, 1)
    assert score["agree_per_reference"] == 0.5 and score["agree_if_both"] == 2 / 3
    assert score["total"] == 6 and score["no_proposal"] == 2
    assert score["per_label"][2]["predictions_on_labelled"] == 2
    assert score["per_label"][3]["agree_if_predicted"] is None
    assert score["by_evidence"][2][7][3] == 1
    with pytest.raises(ValueError):
        matrix(ref, lab, np.ones_like(lab))
    with pytest.raises(ValueError):
        matrix(ref + 1, lab, ev)


def test_grid_uses_nearest_triangle_and_keeps_uncovered_samples():
    # A real raycast loads Open3D. Isolate its import side effects from
    # the pipeline's independent lazy-import regression checks.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import runpy; runpy.run_path('tests/test_holdout.py')['_cast_fixture']()",
        ],
        check=True,
    )


def _cast_fixture():
    v = np.array(
        [
            [-1, -1, 3],
            [1, -1, 3],
            [0, 1, 3],
            [-0.6, -0.6, 2],
            [0.6, -0.6, 2],
            [0, 0.6, 2],
        ]
    )
    rt = scene(v, np.arange(6).reshape(2, 3))
    mat = np.array([[30.0, 0, 10], [0, 30.0, 10], [0, 0, 1.0]])
    cam = (5, None, np.zeros(3), np.eye(3), mat, None, np.array([20, 20]))
    g = dict(step=1.0, nx=4, ny=4, x0=-2.0, y0=-2.0)
    total = np.ones((4, 4), bool)
    core = np.zeros_like(total)
    core[:, 2:] = True
    masks = dict(E=total, C=core, EC=core, outside=~core, semantic=total)
    ids, ref, hits, miss = cast_grid(rt, cam, np.ones((20, 20), "u1"), g, masks, 4)
    assert 1 in ids and 0 < len(ids) < 25
    assert hits["C"].sum() + hits["outside"].sum() == len(ids)
    assert len(ref) == len(ids) and miss[1] == 25 - len(ids)


def test_test_lock_must_cover_current_product(tmp_path):
    x = tmp_path / "product"
    x.write_text("v1")
    p = tmp_path / "lock.json"
    p.write_text(json.dumps(dict(inputs={str(x.resolve()): digest(x)})))
    expected = digest(p)
    require_bound(p, expected, [x])
    x.write_text("v2")
    with pytest.raises(ValueError):
        require_bound(p, expected, [x])
    with pytest.raises(ValueError):
        require_bound(None, expected, [x])
