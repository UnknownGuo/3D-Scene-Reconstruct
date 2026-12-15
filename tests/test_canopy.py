import json
from pathlib import Path
import numpy as np
import pytest
from scratch.m3.refine.canopy import coherent, derive, evidence, green


def opts():
    return json.loads(
        (
            Path(__file__).resolve().parents[1] / "scratch/m3/refine/canopy.json"
        ).read_text()
    )


def test_positive_votes_and_rgb_do_not_override_protected_labels():
    rgb = np.array([[38, 50, 26], [35, 45, 60]], np.uint8)
    assert np.allclose(green(rgb), [18, -2.5])
    label = np.array([0, 1, 2, 3, 4, 5, 6, 7, 2, 4, 5])
    woody = np.array([9, 9, 5, 6, 3, 4, 7, 8, 1, 4, 3])
    building = np.zeros(len(woody))
    building[-1] = 4
    excess = np.full(len(woody), 16)
    excess[[3, -2]] = 2
    assert np.flatnonzero(
        evidence(label, woody, building, np.full(len(label), 10), excess, opts())
    ).tolist() == [2, 3, 4, 5]


def test_crown_requires_spatial_and_height_support():
    shape = (21, 21)
    seed = np.zeros(shape, bool)
    seed[2:10, 2:10] = True
    seed[16:18, 16:18] = True
    high = np.full(shape, 7.0)
    high[3, 3] = 0.5
    crown, support = coherent(
        {"step": 0.5}, high, high, seed, np.ones(shape, bool), opts()
    )
    assert crown[5, 6] and support[5, 6] > 3
    assert not crown[3, 3] and not crown[16:, 16:].any()


def test_edits_are_inferred_and_keep_unknowns():
    data = dict(
        label_id=np.array([0, 2, 4, 5, 1]),
        evidence_type=np.array([0, 1, 1, 1, 2]),
        roof_patch=np.array([0, 0, 0, 1, 0]),
    )
    patch = np.array([False, True, True, False, False])
    lab, ev = derive(data, patch)
    assert lab.tolist() == [0, 3, 3, 5, 1] and ev.tolist() == [0, 2, 2, 1, 2]
    assert data["label_id"].tolist() == [0, 2, 4, 5, 1]
    for i in [0, 3, 4]:
        bad = patch.copy()
        bad[i] = True
        with pytest.raises(ValueError):
            derive(data, bad)


def test_context_cannot_seed_or_override_a_building_or_unknown():
    from scratch.m3.refine.canopy import mixed_candidates, propose

    cfg = opts()
    label = np.array([0, 1, 2, 3, 4, 5, 6, 7, 2, 2])
    views = np.zeros((len(label), 8), int)
    views[:, 3] = 1
    views[2, 3] = 0
    views[4, 1] = 1
    protected = np.zeros(len(label), bool)
    protected[8] = True
    excess = np.full(len(label), 17.0)
    assert np.flatnonzero(
        mixed_candidates(label, protected, views, excess, cfg)
    ).tolist() == [5, 9]
    terrain = {
        "face": np.full((10, 10), 9),
        "top": np.full((10, 10), 8.0),
        "terrain": np.zeros((10, 10)),
        "spread": np.zeros((10, 10)),
    }
    v = np.array([[1.0, 2.0, 8.0], [2.0, 3.0, 8.0], [2.0, 3.0, 9.0]])
    f = np.tile(np.arange(3), (len(label), 1))
    data = dict(
        label_id=label,
        evidence_type=(label != 0).astype("u1"),
        valid_view_count=np.full(len(label), 40),
        roof_patch=protected.astype(int),
    )
    result = propose(
        v,
        f,
        data,
        dict(x0=0.0, y0=0.0, step=0.5, nx=10, ny=10),
        terrain,
        excess,
        views,
        cfg,
    )
    assert not result["seed"].any() and not result["contextual"].any()
    assert np.array_equal(result["label_id"], label)


def test_visible_selection_is_exclusive():
    from scratch.m3.qa.visible_cards import choose

    v = np.arange(18, dtype=float).reshape(6, 3)
    f = np.array([[0, 1, 2], [1, 2, 3], [3, 4, 5]])
    m = np.array([True, False, True])
    groups, ids = choose(v, f, {"one": m, "two": ~m}, 2)
    assert groups == ["one", "one", "two"] and sorted(ids) == [0, 1, 2]
    with pytest.raises(ValueError):
        choose(v, f, {"one": m, "two": m}, 3)
