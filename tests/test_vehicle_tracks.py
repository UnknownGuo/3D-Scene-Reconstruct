from pathlib import Path
import numpy as np
import pytest
from scratch.m4.vehicle.tracks import cluster, plane, isolate, source
from scratch.m3.rf.solve import load_json

OPT = load_json(Path(__file__).resolve().parents[1] / "scratch/m4/vehicle/tracks.json")


def test_train_only():
    with pytest.raises(ValueError, match="held-out"):
        source((5, "a", np.zeros(2)), Path("."), {})
    with pytest.raises(ValueError, match="held-out"):
        source((10, "b", np.zeros(2)), Path("."), {})


def test_two_cars_per_component_not_one():
    # Two cars can share a 3-D component. Duplicate detections do not increase support.
    rows = []
    for x in [0.0, 2.1]:
        for j in range(6):
            a = j * 0.1
            rows.append(
                dict(
                    gi=j + 11,
                    anchor=[x + 0.1 * np.sin(j), 0, 1],
                    unit=[np.sin(a), 0, -np.cos(a)],
                )
            )
    rows.extend([rows[3]] * 8)
    tracks, extra = cluster(rows, OPT)
    assert [len(r["views"]) for r in tracks] == [6, 6]
    assert len(extra) == 8
    for t in tracks:
        assert len({rows[j]["gi"] for j in t["views"]}) == 6
    assert not cluster([dict(r, unit=[0.0, 0.0, -1.0]) for r in rows], OPT)[0]


def test_ground_requires_ring_and_rejects_impassable_slopes():
    rng = np.random.default_rng(321)
    xy = rng.uniform(-5, 5, (300, 2))
    z = 13 + xy @ [0.025, 0.01] + rng.normal(0, 0.01, len(xy))
    z[::8] += 1.0
    cloud = np.column_stack([xy, z])
    p, k = plane(cloud, [0.0, 0.0, 14.0], OPT)
    assert k == "ground" and abs(p["z_at_origin"] - 13) < 0.02
    np.testing.assert_allclose(p["dz_dxy"], [0.025, 0.01], atol=0.003)
    assert plane(cloud[xy[:, 0] > 0], [0.0, 0.0, 14.0], OPT)[0] is None
    cloud[:, 2] += 0.41 * xy[:, 0]
    assert plane(cloud, [0.0, 0.0, 14.0], OPT)[0] is None


def test_component_rejects_neighbour_and_crowded_scene():
    mask = np.zeros((120, 150), bool)
    mask[30:65, 20:100] = True
    box = np.array([20, 30, 100, 65])
    pos, state = isolate(mask, box, [], OPT)
    assert state == "ok" and len(pos) == 35 * 80
    assert isolate(mask, box, np.array([box + [12, 2, 12, 2]]), OPT)[1] == "neighbour"
    mask[30:65, 100:140] = True
    assert isolate(mask, box, [], OPT)[1] == "connected"
    assert isolate(np.zeros_like(mask), box, [], OPT)[1] == "empty"
    with pytest.raises(ValueError, match="invalid"):
        isolate(mask, box[::-1], [], OPT)
