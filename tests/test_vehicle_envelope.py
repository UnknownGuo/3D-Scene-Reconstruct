import numpy as np
from pathlib import Path
import pytest
from scratch.m3.rf.solve import load_json
from scratch.m4.vehicle import envelope as e

OP = load_json(Path(__file__).resolve().parents[1] / "scratch/m4/vehicle/envelope.json")
PL = dict(z_at_origin=-14.0, origin_xy=[11, -4], dz_dxy=[0.09, -0.04])


def test_metric_pose_recovery_from_calibrated_rays_on_slope():
    par = np.array([11.0, -4.0, 1.21, 4.63, 1.81, 1.55])
    shape = e.rounded()
    world = e.place(par, PL, shape)
    mat = e.matrix(par, PL)
    np.testing.assert_allclose(
        (np.column_stack([shape, np.ones(len(shape))]) @ mat.T)[:, :3],
        world,
        atol=1e-10,
    )
    center = world.mean(0)
    dz = (
        world[:, 2]
        - PL["z_at_origin"]
        - (world[:, :2] - PL["origin_xy"]) @ PL["dz_dxy"]
    )
    assert abs(dz.min()) < 1.0e-12 and np.linalg.det(mat[:3, :3]) > 0
    source = []
    for angle in np.arange(5) * 1.1:
        camera = center + [55 * np.cos(angle), 55 * np.sin(angle), 60.0]
        unit = center - camera
        unit /= np.linalg.norm(unit)
        right = np.cross(unit, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        ray = world - camera
        source.append(
            (
                camera,
                np.stack((right, np.cross(unit, right), unit), axis=1),
                ray / np.linalg.norm(ray, axis=1, keepdims=True),
            )
        )
    spec = e.polar(source, center, 20)
    assert abs(e.errors(world, spec)).max() < 1.0e-9
    got, info = e.solve(spec, center, PL, shape, par[-1], OP)
    assert info["converged"] and not info["bound"]
    np.testing.assert_allclose(got, par, atol=5.0e-5)


def test_collision_eliminates_duplicates_in_both_orderings():
    def case(n, q, x):
        p = np.array([x, 0, 0, 4.55, 1.89, 1.55])
        return dict(
            track=n,
            fit_iou=q,
            fit=[1, 2],
            base=[x, 0, 1],
            footprint=e.area(p, PL).tolist(),
            dimensions=p[3:].tolist(),
            reasons=[],
        )

    for step in [1, -1]:
        rows = [case(4, 0.88, 0), case(5, 0.83, 0.2), case(6, 0.74, 6)]
        result = e.collisions(rows[::step], 0.15)
        assert [r["track"] for r in result] == [4, 6]
        assert (
            rows[1]["reasons"] == ["occupancy_conflict"]
            and rows[1]["conflict_with"] == 4
        )


def test_no_holdback_leak_or_front_rear_claim():
    with pytest.raises(ValueError, match="leaking"):
        e.measure(dict(views=[2, 3]), dict(fit=[2], check=[2]), [], {}, OP)
    with pytest.raises(ValueError, match="camera"):
        e.observation(
            dict(gi=20),
            (20,),
        )
    with pytest.raises(ValueError, match="paired"):
        e.poles(15)
    x = np.array([1.0, 2.0, 0.0, 1.0, 1.0, 1.0])
    y = x.copy()
    y[2] = np.pi
    assert e.compare(x, y)["axis_deg"] < 1e-8
