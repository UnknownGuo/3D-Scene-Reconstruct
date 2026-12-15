from pathlib import Path
import numpy as np
import pytest
from scratch.m3.rf.solve import load_json
from scratch.m4.vehicle.crops import partition, select, crop
from scratch.m4.vehicle.recognize import prompts, validate, image

OPT = load_json(Path(__file__).resolve().parents[1] / "scratch/m4/vehicle/crops.json")


def test_balanced_language_bank():
    names, text = prompts(OPT)
    assert {
        "sedan",
        "suv",
        "van",
        "mpv",
        "box_truck",
        "flatbed",
        "bus",
        "pickup",
        "background",
    }.issubset(names)
    assert len(text) == len(names) * 3
    with pytest.raises(ValueError, match="unbalanced"):
        prompts(dict(OPT, classes={"x": ["one"]}))


def test_disjoint_views_and_oblique_diversity():
    rows = [
        dict(
            gi=1 + j * 10,
            unit=[np.sin(x), 0, -np.cos(x)],
            pixels=200,
            vehicle_hits=3,
            ray_count=3,
            p_sam=0.9,
        )
        for j, x in enumerate(
            [0.56, 0.56, 0.56, 0.56, -0.56, -0.56, 0.9, 0.23, 0.0, 0.05]
        )
    ]
    ids = list(range(10))
    fit, test = partition(rows, ids, OPT)
    assert len(fit) == 8 and len(test) == 2 and set(fit).isdisjoint(test)
    assert (fit, test) == partition(rows, ids[::-1], OPT)
    assert select(rows, ids[:5], 2, OPT) == [0, 4]
    with pytest.raises(ValueError):
        partition(rows, ids[:4], OPT)
    with pytest.raises(ValueError):
        partition(rows, ids + [0], OPT)
    with pytest.raises(ValueError):
        partition([dict(r, gi=5) for r in rows], ids, OPT)


def test_photometric_window_keeps_center_pixels_and_does_not_read_test(tmp_path):
    photo = np.zeros((300, 300, 3), np.uint8)
    y, x = np.mgrid[70:230:6, 30:270:6]
    photo[80:200, 45:218] = [4, 210, 67]
    q = dict(scale=np.array([6.0, 6.0]), xy=np.column_stack((x.ravel(), y.ravel())))
    rgb, (left, t, r, b) = crop(photo, q, OPT)
    assert rgb.shape == (b - t, r - left, 3)
    assert np.max(np.abs(rgb[120 - t, 120 - left].astype(int) - photo[120, 120])) <= 1
    with pytest.raises(ValueError, match="held-out"):
        image(tmp_path, dict(file="absent.jpg", gi=20))


def test_classifier_logit_shape_and_nan():
    names = ["a", "b"]
    rows = [{"prompt_logits": [[1, 2], [2, 3]]}]
    validate(rows, [7], names)
    for record, keys in [
        (rows, [7, 7]),
        ([dict(prompt_logits=[[1, np.nan], [2, 3]])], [7]),
        ([dict(prompt_logits=[[1, 2]])], [7]),
    ]:
        with pytest.raises(ValueError):
            validate(record, keys, names)
