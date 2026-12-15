from pathlib import Path
import numpy as np
import pytest
from scratch.m3.rf.solve import load_json
from scratch.m4.vehicle import proposal as pr

OPT = load_json(
    Path(__file__).resolve().parents[1] / "scratch/m4/vehicle/proposal.json"
)


def target(x, feat, gi, box=1):
    return dict(
        track=x,
        features=np.array([feat, 0]),
        per_view=np.tile([feat, 0], (4, 1)),
        keys={(gi, box)},
        center=np.array([float(x), 1.0]),
        similarities=np.tile([0.0, 3.0, 2.0], (4, 1)),
        matches={"suv": dict(reasons=[], heading=dict(resolved=False))},
    )


def test_never_learn_physical_identity_or_an_own_detection():
    case = target(1, 0, 7)
    reference = [
        target(2, 0, 8),
        target(21, 0, 7),
        target(52, 0, 8),
        target(32, 0, 7, 2),
    ]
    assert pr.guard(reference, case, 10).tolist() == [False, False, True, True]
    with pytest.raises(ValueError):
        pr.discriminate(np.eye(2), np.ones(2), np.zeros((1, 2)), 0.3)


def test_distinguish_proposal_geometry_and_heading():
    rows = [target(50 + i, i % 2 * 2 - 1, 30 + i) for i in range(24)]
    y = np.tile([-1, 1], 12)
    names = ["van", "sedan", "suv"]
    for v, label, reason in [
        (1, "suv", "front_unresolved"),
        (-1, "sedan", "type_pose_conflict"),
        (0.05, None, "uncertain_type"),
    ]:
        q = pr.proposal(target(1, v, 7), rows, y, names, OPT)
        assert q["proposal"] == label and reason in q["reasons"]
    row = target(1, -1, 7)
    row["similarities"][:] = [5.0, 1.0, 1.0]
    assert pr.proposal(row, rows, y, names, OPT)["proposal"] == "van"
    row["similarities"][:] = [1.25, 1.0, 1.0]
    assert pr.proposal(row, rows, y, names, OPT)["proposal"] is None
