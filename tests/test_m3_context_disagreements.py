import numpy as np
import pytest

from scratch.m3.qa import context_disagreements as cd


def test_join_source_face_without_nearest_patch():
    select = np.array([[1, 0, 1], [1, 0, 0]], bool)
    core = np.array([[1, 1, 0], [1, 1, 0]], bool)
    entries = np.array([[3, -1, 2], [4, -1, -1]], int)
    assert cd.component_map(select, core, entries, np.array([2, 3])) == {
        3: "K01",
        2: "P01",
    }
    with pytest.raises(ValueError, match="unscored"):
        cd.component_map(select, core, entries, np.array([9]))
    entries[0, 2] = 3
    with pytest.raises(ValueError, match="ambiguous"):
        cd.component_map(select, core, entries, np.array([3]))


def test_pair_replay_respects_reference_zero_and_repeated_rays():
    labels = np.array([6, 6, 2, 6, 6, 0])
    faces = np.array([5, 5, 5, 3, 1, 3])
    hits = np.array([1, 1, 1, 0, 1, 1], bool)
    px = np.array([[1, 3], [2, 3], [3, 3], [4, 3], [5, 3], [6, 3]])
    scale = np.array([3.0, 2.0])
    lookup = {5: "K04", 3: "K07"}
    counts, uv = cd.draws(labels, faces, hits, px, scale, lookup)
    assert counts.tolist() == [1, 0, 1, 0, 0, 0, 2, 0]
    assert [q["uv"] for q in uv] == [[4.5, 7.0], [7.5, 7.0]]
    assert cd.collect([q["part"] for q in uv]) == {"K04": 2}
    with pytest.raises(ValueError):
        cd.draws(labels, faces, hits, px, scale * 0, lookup)


def test_private_sheet_has_an_untouched_and_a_marked_side():
    im = np.zeros((50, 50, 3), np.uint8)
    draw = cd.crop(im, np.array([100, 100]), [[50.0, 50.0]], 16)
    assert draw.shape == (16, 32, 3)
    assert not draw[:, :16].any() and draw[:, 16:].any()
