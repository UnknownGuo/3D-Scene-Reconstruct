import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

from scratch.m3.refine.appearance import sample, supported, refine


def opts():
    return json.loads(
        (
            Path(__file__).resolve().parents[1] / "scratch/m3/refine/appearance.json"
        ).read_text()
    )


def test_strong_colour_requires_multiple_visible_directions():
    visible = np.array([6, 6, 6, 2, 8, 3])
    green = np.array([6, 4, 3, 2, 0, 3])
    sectors = np.array([1, 2, 2, 2, 0, 2])
    assert supported(visible, green, sectors, opts()).tolist() == [
        False,
        True,
        False,
        False,
        False,
        True,
    ]
    with pytest.raises(ValueError):
        supported(visible, green + 1, sectors, opts())


def test_color_channels_and_border():
    img = np.full((6, 6, 3), [10, 35, 22], np.uint8)
    img[3, 3] = [255, 0, 0]
    assert sample(img, np.array([[3, 3]]), 1).tolist() == [[22.0, 35.0, 10.0]]
    with pytest.raises(ValueError):
        sample(img, np.array([[0, 0]]), 1)


def test_refused_proposal_restores_original_evidence():
    data = dict(
        label_id=np.array([0, 1, 2, 3, 4]),
        evidence_type=np.array([0, 1, 1, 1, 1]),
        roof_patch=np.zeros(5, int),
    )
    proposal = {
        "inferred": np.array([False, False, True, False, True]),
        "woody_faces": np.array([False, False, True, True, True]),
    }
    verified = dict(supported=np.array([True, False]))
    out = refine(SimpleNamespace(data=data), proposal, np.array([2, 4]), verified)
    assert out["label_id"].tolist() == [0, 1, 3, 3, 4]
    assert out["evidence_type"].tolist() == [0, 1, 2, 1, 1]
    assert np.flatnonzero(out["woody_faces"]).tolist() == [2, 3]
    with pytest.raises(ValueError):
        refine(SimpleNamespace(data=data), proposal, np.array([4, 2]), verified)
