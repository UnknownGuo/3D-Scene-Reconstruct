from pathlib import Path
import json
import numpy as np
import pytest

from scratch.m3.refine.elevated import elevated, classify, derive

cfg = json.loads(
    (
        Path(__file__).resolve().parents[1] / "scratch/m3/refine/elevated.json"
    ).read_text()
)


def test_unreliable_terrain_and_small_offsets_excluded():
    a = np.array([12, 13, 14, 15, 16, 17, 18.0])
    good = elevated(
        a,
        np.array([10, 10, 10, 10, 10, np.nan, 10]),
        np.array([1, 1, 1, 17, 1, 1, 1]),
        np.array([0.1, 0.1, 0.2, 0.4, 2, 0.1, 0.1]),
        np.array([1, 1, 1, 1, 1, 1, 0], bool),
        cfg,
    )
    assert good.tolist() == [False, False, True, False, False, False, False]


def test_elevated_building_and_tree_need_independent_support():
    n = 8
    c = dict(
        valid=np.full(n, 6),
        wall_votes=np.array([3, 2, 2, 0, 0, 0, 0, 0]),
        wood_votes=np.array([0, 0, 0, 2, 2, 0, 2, 2]),
        near_wall=np.array([1, 0, 1, 0, 0, 0, 0, 0], bool),
        near_tree=np.array([0, 0, 1, 1, 1, 1, 0, 0], bool),
        height=np.array([10] * 7 + [25]),
        rough=np.ones(n, bool),
        excess=np.full(n, 13),
        roof=np.array([0, 0, 0, 0, 1, 0, 0, 0], bool),
        nz=np.full(n, 0.3),
    )
    green = np.array([0, 0, 1, 1, 1, 1, 0, 1], bool)
    assert classify(c, green, cfg).tolist() == [1, 0, 0, 3, 0, 3, 0, 0]


def test_no_unrelated_crown_or_observation_and_no_mutation():
    old = dict(
        label_id=np.array([2, 4, 3, 2, 3, 1, 0, 6, 7]),
        evidence_type=np.array([1, 1, 2, 2, 1, 1, 0, 1, 1]),
        woody_faces=np.array([0, 0, 1, 0, 1, 0, 0, 0, 0], bool),
        crown=np.array([[0, 0, 0, 1, 0]], bool),
    )
    top = dict(face=np.array([[0, 1, 2, 4, -1]]))
    r = derive(old, top, np.array([0, 1, 3]), np.array([3, 1, 0]))
    assert r["evidence_type"].tolist() == [2, 2, 2, 0, 1, 1, 0, 1, 1]
    assert old["label_id"][0] == 2 and r["label_id"].tolist() == [
        3,
        1,
        3,
        0,
        3,
        1,
        0,
        6,
        7,
    ]
    assert r["crown"].tolist() == [[True, False, False, True, False]]
    for z in ([5], [6], [7], [8], [-1], [0, 0], [3, 1]):
        with pytest.raises(ValueError):
            derive(old, top, np.array(z), np.zeros(len(z)))
