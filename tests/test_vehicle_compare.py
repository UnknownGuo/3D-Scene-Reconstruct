from pathlib import Path
import json
import numpy as np
import pytest
from scratch.m4.vehicle import compare as c


def opts():
    return json.loads(Path(c.__file__).with_suffix(".json").read_text())


def test_mask_association_refuses_competing_objects_and_multiple_masks():
    a = dict(
        center=np.array([40.0, 40.0]),
        lo=np.array([30, 30]),
        hi=np.array([50, 50]),
        ambiguous=False,
    )
    status, use = c.match({11: [41, 40], 21: [40, 42]}, [a], opts())
    assert status == {11: "ambiguous", 21: "ambiguous"} and not use
    status, use = c.match({11: [41, 40], 21: [60, 42]}, [a], opts())
    assert use == {11: 0} and status[21] == "no_mask"
    assert not c.match({11: [41, 40]}, [a, a], opts())[1]
    assert not c.match({11: [41, 40]}, [dict(a, ambiguous=True)], opts())[1]


def test_layer_depth_tie_is_not_an_unconditional_win():
    idx = np.array([-1, 0, 1, 1, 2])
    depths = np.array([np.inf, 1, 2, 4, 3.0])
    static = np.array([np.inf, 2, 2, 3.0, np.inf])
    a = c.visible_owner(idx, depths, static, np.array([9, 3, 0]))
    assert a.tolist() == [0, 9, 0, 0, 0]
    with pytest.raises(ValueError):
        c.visible_owner(idx, depths, static, np.array([9, 3]))
    m = np.array([[0, 1, 1], [1, 0, 0]], bool)
    assert c.overlap(m, m)["iou"] == 1
    assert c.overlap(m, ~m)["iou"] == 0
    with pytest.raises(ValueError):
        c.overlap(m[:0], m[:0])


def test_unpack_nonbyte_width_and_overlapping_masks():
    boxes = np.array([[7, 0.5, 0.92, 10, 10, 36, 34], [7, 0.8, 0.9, 12, 10, 38, 34]])
    masks = np.zeros((2, 41, 43), bool)
    masks[0, 10:34, 10:36] = True
    masks[1, 10:34, 12:38] = True
    flags = c.proposals(boxes, np.packbits(masks, axis=-1), 43, opts())
    assert len(flags) == 2 and all(x["ambiguous"] for x in flags)
    assert all(x["pixels"] == 26 * 24 for x in flags)
    np.testing.assert_array_equal(flags[1]["mask"], masks[1])


def test_aggregate_does_not_pass_one_frame_or_wrong_object():
    from collections import Counter

    by = {
        11: dict(
            flags=[],
            pose=dict(fit_iou=0.9, check_iou=0.9, body="van"),
            anchor=np.zeros(3),
        )
    }
    items = {5: ((5, None, np.array([0.0, 0.0, 5.0])), None, None)}
    cases = [
        dict(
            gi=5,
            track=11,
            scores={k: dict(iou=0.92) for k in ["kit", "macro", "paired"]},
        )
    ]
    row = c.summarize(cases, by, items, {11: Counter(paired=1)}, opts())[0]
    assert set(row["limitations"]) == {"insufficient_photos", "angle", "no_improvement"}
